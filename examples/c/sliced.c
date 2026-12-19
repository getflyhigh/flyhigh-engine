/* A C host's display loop with the Pacer, pair slices and GPU times, in which no call waits for the GPU: the frames'
 * kinds and the GPU times come back on later ticks. A synthetic 60 fps game captured on every tick of a 240 Hz clock
 * for two seconds: each capture is compared with the last new frame and a repeat is dropped; presenting is left out.
 * Prints how long the engine calls of a tick took. Build with the CMakeLists.txt next to this file; run from the
 * repository root, or pass the model directory as the first argument and an adapter selector (fh_adapters_json) as the
 * second. */
#ifndef _WIN32
#define _POSIX_C_SOURCE 199309L /* clock_gettime and nanosleep under a strict -std=c11 */
#endif
#include "flyhigh.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef _WIN32
#include <windows.h>
static double now_ms(void) {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return 1e3 * (double)c.QuadPart / (double)f.QuadPart;
}
static void sleep_until(double t) {
    while (now_ms() < t) Sleep(0);
}
#else
#include <time.h>
static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1e3 * (double)t.tv_sec + 1e-6 * (double)t.tv_nsec;
}
static void sleep_until(double t) {
    double left = t - now_ms();
    if (left > 0) {
        struct timespec d = {(time_t)(left / 1e3), (long)(fmod(left, 1e3) * 1e6)};
        nanosleep(&d, NULL);
    }
}
#endif

#ifndef W
#define W 256
#define H 192
#endif
#define OUTPUTS 8
#define MAX_REQUESTS 64
#define TICKS 480

static double took[TICKS];

static int by_value(const void* a, const void* b) {
    double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}

static uint8_t pixels[4][W * H * 4];

static void frame(float dx, uint8_t* v) {
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            float u = (x - dx) * 0.07f;
            uint8_t* p = v + (y * W + x) * 4;
            p[0] = (uint8_t)(128.0f + 100.0f * sinf(u));
            p[1] = (uint8_t)(128.0f + 100.0f * cosf(u * 0.7f + y * 0.05f));
            p[2] = (uint8_t)(128.0f + 90.0f * sinf(u + y * 0.05f));
            p[3] = 255;
        }
}

static FhEngine* engine;
static FhStream* stream;
static FhPacer* pacer;
static int next_out;

static int fail(const char* what) {
    fprintf(stderr, "%s: %s\n", what, fh_last_error());
    return 1;
}

/* the requests of the last pacer call, generated round robin into the outputs (a real host skips the ones it still
 * presents) */
static void generate(double now) {
    FhRequest req[MAX_REQUESTS];
    int n = fh_pacer_requests(pacer, req, MAX_REQUESTS);
    if (n > MAX_REQUESTS) n = MAX_REQUESTS; /* a real host grows its array and asks again */
    for (int i = 0; i < n; i++) {
        int out = next_out++ % OUTPUTS;
        if (fh_stream_generate(stream, engine, req[i].t, (uint32_t)out) == 1)
            fh_pacer_generated(pacer, now, req[i].id, (uint32_t)out);
        else
            fh_pacer_skipped(pacer, req[i].id);
    }
}

int main(int argc, char** argv) {
    const char* models = argc > 1 ? argv[1] : "models";
    FhEngineOptions eo;
    fh_engine_options_init(&eo, sizeof eo);
    if (argc > 2) eo.adapter = argv[2];
    engine = fh_engine_create(&eo);
    if (!engine) return fail("fh_engine_create");
    FhModel* model = fh_model_load(models);
    if (!model) return fail("fh_model_load");
    FhSessionOptions so;
    fh_session_options_init(&so, sizeof so, W, H);
    FhStreamOptions sto;
    fh_stream_options_init(&sto, sizeof sto);
    sto.outputs = OUTPUTS;
    stream = fh_stream_create(engine, model, &so, &sto);
    if (!stream || fh_stream_warm_up(stream, engine) < 0) return fail("stream");
    fh_stream_set_gpu_timing(stream, 1);
    /* a capture repeats a picture exactly: new is any changed pixel (a region would leave a cursor or a clock out) */
    fh_stream_set_held_test(stream, 0, 0, 0, 0, 0);

    FhPacerOptions po;
    fh_pacer_options_init(&po, sizeof po);
    po.low_latency = 1;
    po.slice_pair = 1;
    pacer = fh_pacer_create(&po);

    for (int i = 0; i < 4; i++) frame(4.0f * (float)i, pixels[i]);
    const double tick_ms = 1000.0 / 240.0, start = now_ms();
    double arrived = start;
    int previous = -1, slot = -1, waiting = 0, sources = 0, repeats = 0;
    uint64_t pairs = 0, mids = 0;
    FhGpuTimes g = {NAN, NAN, 0, 0};
    for (int tick = 0; tick < TICKS; tick++) {
        double now = start + tick * tick_ms;
        sleep_until(now);
        double t0 = now_ms();

        FhTick t;
        fh_pacer_tick(pacer, now, &t); /* present t.frame_id here */
        generate(now);
        /* the pair's next slice after the present; its in-betweens once the last is out */
        if (fh_stream_slices_left(stream) > 0 && fh_stream_slice(stream) == 0 && fh_pacer_pair_ready(pacer, now) > 0)
            generate(now);

        /* a capture: write it, start its classification against the last new frame */
        if (!waiting) {
            uint32_t in_use[1] = {(uint32_t)previous};
            slot = fh_stream_next_input(stream, in_use, previous < 0 ? 0 : 1);
            fh_stream_write_rgba(stream, engine, (uint32_t)slot, pixels[tick / 4 % 4], sizeof pixels[0]);
            arrived = now;
            int started = previous < 0 ? 0 : fh_stream_classify_begin(stream, engine, (uint32_t)previous,
                                                                       (uint32_t)slot);
            if (started < 0) return fail("fh_stream_classify_begin");
            waiting = started == 1 ? 1 : 2;
        }
        /* its kind back (2: the first frame, or no classifier: motion), then the Pacer and the push */
        FhClassification c = {0};
        int known = waiting == 2;
        if (waiting == 1) {
            int r = fh_stream_classified(stream, engine, &c);
            if (r < 0) return fail("fh_stream_classified");
            known = r == 1;
        }
        if (known && c.kind == 2) {
            /* a repeat: neither the Pacer nor the stream sees it, and the next capture is compared with previous */
            waiting = 0;
            repeats++;
        } else if (known) {
            FhSourceFrame f = {(uint32_t)slot, arrived, c.kind, waiting == 1, c.motion, 0};
            fh_pacer_source_frame(pacer, now, &f);
            generate(now);
            fh_stream_set_pair_slices(stream, (uint32_t)fh_pacer_pair_slices(pacer));
            FhPush p;
            if (fh_pacer_wants_pair(pacer) == 1)
                fh_stream_push(stream, engine, (uint32_t)slot, f.pts_ms, &p);
            else
                fh_stream_push_idle(stream, engine, (uint32_t)slot, f.pts_ms, &p);
            if (fh_stream_slices_left(stream) == 0 && fh_pacer_pair_ready(pacer, now) > 0) generate(now);
            previous = slot;
            waiting = 0;
            sources++;
        }

        /* the GPU times that came back feed the Pacer's cost model */
        fh_stream_gpu_times(stream, engine, &g);
        if (g.pairs > pairs) fh_pacer_cost_sample(pacer, now, 0, g.pair_ms);
        if (g.mids > mids) fh_pacer_cost_sample(pacer, now, 1, g.mid_ms);
        pairs = g.pairs;
        mids = g.mids;

        took[tick] = now_ms() - t0;
    }
    qsort(took, TICKS, sizeof took[0], by_value);
    printf("%d source frames, %d repeated captures dropped, %llu pairs and %llu in-betweens timed (the last %.3f and "
           "%.3f GPU ms); a tick's calls took %.3f ms (median), %.3f (99th percentile), %.3f at most\n",
           sources, repeats, (unsigned long long)pairs, (unsigned long long)mids, g.pair_ms, g.mid_ms,
           took[TICKS / 2], took[TICKS * 99 / 100], took[TICKS - 1]);
    fh_pacer_destroy(pacer);
    fh_stream_destroy(stream);
    fh_model_destroy(model);
    fh_engine_destroy(engine);
    return 0;
}
