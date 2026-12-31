#include <math.h>
#include <stdio.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#else
#include <pthread.h>
#endif
#include <unistd.h>
#include <stdlib.h>
#include <time.h>

static double now(void) {
    struct timespec s;
    clock_gettime(CLOCK_MONOTONIC, &s);
    return s.tv_sec * 1e9 + s.tv_nsec;
}

static inline void add(double x, double *sum, double *error) {
    double y = x - *error, total = *sum + y;
    *error = (total - *sum) - y;
    *sum = total;
}

static void pairs(const double *restrict x, size_t n, size_t t, double *restrict out) {
    double cd = 0, lm = 0, ec = 0, el = 0;
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < i; j++) {
            double lane[8] = {0};
            size_t k = 0;
            for (; k + 8 <= t; k += 8)
                for (int b = 0; b < 8; b++)
                    lane[b] += x[i*t+k+b] * x[j*t+k+b];
            double r = 0, tail = 0;
            for (int b = 0; b < 8; b++) r += lane[b];
            for (; k < t; k++) tail += x[i*t+k] * x[j*t+k];
            r += tail;
            add(r, &cd, &ec);
            add(r*r, &lm, &el);
        }
    }
    if (!isfinite(cd) || !isfinite(lm)) exit(3);
    out[0] = cd * sqrt(2. * t / (n*(n-1)));
    out[1] = lm * t;
}

static void rolling(const double *restrict rows, size_t units, size_t t,
                    size_t window, double *restrict out) {
    size_t count = t-window+1, n = window-1;
    double inv = 1.0/n, df = n-2;
    for (size_t u = 0; u < units; u++) {
        for (size_t start = 0; start < count; start += 1024) {
            const double *x = rows + u*t + start;
            double base = x[0], sum = 0, ss = 0, cross = 0;
            for (size_t i = 0; i < n; i++) {
                double a = x[i]-base;
                sum += a;
                ss += a*a;
                cross += a*(x[i+1]-base);
            }
            size_t len = count-start < 1024 ? count-start : 1024;
            for (size_t i = 0; i < len; i++) {
                double a = x[i]-base, b = x[i+n]-base;
                double next = sum+(b-a), sq = ss+(b*b-a*a);
                double xx = ss-sum*sum*inv, yy = sq-next*next*inv, xy = cross-sum*next*inv;
                double det = xx*yy-xy*xy;
                if (xx <= ss*1e-12 || det <= xx*yy*1e-12) exit(3);
                out[u*count+start+i] = (xy-xx)*sqrt(df/det);
                if (start+i+window < t)
                    cross += b*(x[i+window]-base)-a*(x[i+1]-base);
                sum = next;
                ss = sq;
            }
        }
    }
    for (size_t i = 0; i < count*units; i++) if (!isfinite(out[i])) exit(3);
}

struct task {
    const double *x;
    size_t units, t, window;
    double *out;
};

#ifdef __APPLE__
static void worker(void *data, size_t i) {
    const struct task *job = data;
    rolling(job->x + i*job->t, 1, job->t, job->window,
            job->out + i*(job->t-job->window+1));
}
#else
static void *worker(void *data) {
    struct task *job = data;
    rolling(job->x, job->units, job->t, job->window, job->out);
    return NULL;
}
#endif

static void parallel(const double *x, size_t units, size_t t, size_t w, double *out) {
#ifdef __APPLE__
    struct task job = {x, units, t, w, out};
    dispatch_apply_f(units, DISPATCH_APPLY_AUTO, &job, worker);
#else
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    size_t workers = cpus < 1 ? 1 : (size_t)cpus;
    size_t per = (units + workers - 1) / workers;
    size_t chunks = (units + per - 1) / per;
    if (chunks == 1 || units*t < 200000) {
        rolling(x, units, t, w, out);
        return;
    }
    struct task jobs[chunks];
    for (size_t i = 0; i < chunks; i++) {
        size_t start = i*per;
        jobs[i] = (struct task){x + start*t, units-start < per ? units-start : per,
                                t, w, out + start*(t-w+1)};
    }
    pthread_t threads[chunks];
    for (size_t i = 1; i < chunks; i++) {
        if (pthread_create(&threads[i], NULL, worker, &jobs[i])) exit(4);
    }
    rolling(x, per, t, w, out);
    for (size_t i = 1; i < chunks; i++)
        if (pthread_join(threads[i], NULL)) exit(4);
#endif
}

int main(int argc, char **argv) {
    if (argc != 4) return 1;
    size_t t = strtoul(argv[1], NULL, 10), w = strtoul(argv[2], NULL, 10);
    size_t iters = strtoul(argv[3], NULL, 10);
    FILE *f = fopen("target/rows.bin", "rb");
    if (!f || t < 3 || w > t || (w && w < 4) || !iters) return 1;
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    rewind(f);
    if (len <= 0 || len % sizeof(double) || len/sizeof(double) % t) return 2;
    size_t units = len/sizeof(double)/t, count = w ? units*(t-w+1) : 2;
    double *x = malloc(len), *out = malloc(count*sizeof(double));
    if (!x || !out || fread(x, 1, len, f) != (size_t)len) return 2;
    fclose(f);
    for (int i = 0; i < 12; i++) {
        double start = now();
        for (size_t j = 0; j < iters; j++) {
            __asm__ volatile("" ::: "memory");
            if (w) parallel(x, units, t, w, out);
            else pairs(x, units, t, out);
            __asm__ volatile("" ::: "memory");
        }
        double ns = (now()-start)/iters;
        if (i >= 3) printf("%.17g\n", ns);
    }
    f = fopen("target/output.bin", "wb");
    if (!f || fwrite(out, sizeof(double), count, f) != count) return 2;
    fclose(f);
    free(x);
    free(out);
}
