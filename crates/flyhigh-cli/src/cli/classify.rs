//! `classify`: every pair of a video through the Stream's classifier, at the source's own size and in the order a video
//! host uses (classify the pair, then push); one JSON line per pair.

use anyhow::{Context, Result};
use flyhigh_engine::stream::classify::HeldTest;
use flyhigh_engine::stream::{Classifier, HeldFrames, SceneCut, Thresholds};
use flyhigh_engine::Gpu;
use std::io::{Read, Write};

#[derive(clap::Args)]
pub struct Args {
    /// any ffmpeg input
    pub input: String,
    /// start this many seconds in
    #[arg(long, default_value_t = 0.0)]
    pub from: f64,
    /// stop after this many seconds (0 = to the end)
    #[arg(long, default_value_t = 0.0)]
    pub seconds: f64,
    /// held drawings re-timed (cadence): the first change after a held frame stays motion
    #[arg(long)]
    pub cadence: bool,
    /// `scene_cut` threshold, mean per-channel difference 0..1
    #[arg(long, default_value_t = SceneCut::default().threshold)]
    pub scene_cut: f32,
    /// as a realtime host: no bursts
    #[arg(long)]
    pub realtime: bool,
    /// held frames off
    #[arg(long)]
    pub no_held: bool,
    /// the held test's region, x,y,w,h in frame pixels (default: the whole frame)
    #[arg(long, value_parser = parse_region)]
    pub region: Option<[u32; 4]>,
    /// the held test compares every pixel of the region at this noise level, 0..255 (a capture's repeat test)
    #[arg(long)]
    pub exact: Option<u8>,
    /// the JSON lines go to this file instead of stdout
    #[arg(long)]
    pub out: Option<String>,
}

fn parse_region(s: &str) -> Result<[u32; 4], String> {
    let v: Vec<u32> =
        s.split(',').map(|p| p.trim().parse().map_err(|e| format!("{p}: {e}"))).collect::<Result<_, _>>()?;
    v.try_into().map_err(|_| format!("'{s}' is not x,y,w,h"))
}

fn source_info(input: &str) -> Result<(u32, u32, f64)> {
    let probe = std::process::Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate",
            "-of",
            "csv=p=0",
            input,
        ])
        .output()
        .context("ffprobe")?;
    let line = String::from_utf8_lossy(&probe.stdout).trim().to_string();
    anyhow::ensure!(
        probe.status.success(),
        "ffprobe could not read {input}: {}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let mut parts = line.split(',').map(str::trim);
    let (Some(w), Some(h), Some(rate)) = (parts.next(), parts.next(), parts.next()) else {
        anyhow::bail!("ffprobe gave '{line}' for {input}");
    };
    let fps = match rate.split_once('/') {
        Some((n, d)) => n.parse::<f64>()? / d.parse::<f64>()?,
        None => rate.parse()?,
    };
    anyhow::ensure!(fps.is_finite() && fps > 0.0, "ffprobe gave no frame rate for {input}");
    Ok((w.parse()?, h.parse()?, fps))
}

pub fn run(cmd: Args) -> Result<()> {
    let (w, h, fps) = source_info(&cmd.input)?;
    let mut args =
        vec!["-v".to_string(), "error".into(), "-ss".into(), cmd.from.to_string(), "-i".into(), cmd.input.clone()];
    if cmd.seconds > 0.0 {
        args.extend(["-t".into(), cmd.seconds.to_string()]);
    }
    args.extend(["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgba", "-"].map(String::from));
    let mut dec = std::process::Command::new("ffmpeg")
        .args(&args)
        .stdout(std::process::Stdio::piped())
        .spawn()
        .context("ffmpeg decode")?;
    let src = dec.stdout.take().unwrap();
    let result = classify_all(&cmd, src, w, h, fps);
    if result.is_err() {
        let _ = dec.kill();
    }
    let status = dec.wait()?;
    result?;
    anyhow::ensure!(status.success(), "ffmpeg could not decode {}: {status}", cmd.input);
    Ok(())
}

fn classify_all(cmd: &Args, mut src: impl Read, w: u32, h: u32, fps: f64) -> Result<()> {
    // without the capability report of `Gpu::new`: stdout carries only the JSON lines
    let gpu = Gpu::new_with(&flyhigh_engine::api::EngineOptions::from_env())?;
    let held = HeldFrames::default();
    let mut classifier = Classifier::new(
        &gpu,
        Thresholds {
            cut_mean: Some(cmd.scene_cut),
            hold_mean: (!cmd.no_held).then_some(held.mean),
            hold_max: held.max,
            step_after_hold: !cmd.cadence && !cmd.no_held,
            burst: !cmd.realtime,
        },
    );
    classifier.set_held_test(HeldTest { region: cmd.region, exact: cmd.exact });
    let size = wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 };
    let slots: Vec<_> = (0..2)
        .map(|_| {
            let t = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("fh_classify_in"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let v = t.create_view(&Default::default());
            (t, v)
        })
        .collect();
    let mut out: Box<dyn Write> = match &cmd.out {
        Some(path) => {
            Box::new(std::io::BufWriter::new(std::fs::File::create(path).with_context(|| format!("create {path}"))?))
        }
        None => Box::new(std::io::BufWriter::new(std::io::stdout().lock())),
    };
    let mut frame = vec![0u8; (w * h * 4) as usize];
    for n in 0usize.. {
        match src.read_exact(&mut frame) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e).context("read the decoded frames"),
        }
        let slot = n % 2;
        gpu.queue.write_texture(
            slots[slot].0.as_image_copy(),
            &frame,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
            size,
        );
        if n > 0 {
            let prev = 1 - slot;
            let c = classifier
                .begin(&gpu, (prev, &slots[prev].1), (slot, &slots[slot].1))
                .context("classifier busy")?
                .block(&gpu)?;
            let at = cmd.from + n as f64 / fps;
            writeln!(out, "{{\"n\":{n},\"at\":{at:.3},\"c\":{}}}", serde_json::to_string(&c)?)?;
        }
        classifier.pushed(slot);
    }
    out.flush()?;
    Ok(())
}
