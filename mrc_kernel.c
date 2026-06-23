/*
 * mrc_kernel.c -- Multi-Objective Resilient Covert Optimization Kernel
 *
 * Reference implementation: cognitive radio network simulation,
 * path loss computation, SINR model, Shannon capacity,
 * detection probability, and NSGA-II-like Pareto optimization.
 *
 * Compile: gcc -O2 -lm -o mrc_kernel mrc_kernel.c
 * Usage:   ./mrc_kernel
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

#define N_SU 8
#define N_PU 3
#define N_CH 16
#define BW  20e6f
#define NOISE_DBM_HZ -174.0f
#define SU_PWR_DBM 20.0f
#define POP_SIZE 50
#define N_GEN 20

/* ---------- utility --------------------------------------------------- */

static float randf() { return (float)rand() / RAND_MAX; }
static float randn(float mu, float s) {
    float u1 = randf(), u2 = randf();
    return mu + s * sqrtf(-2.0f * logf(u1 + 1e-30f)) * cosf(2.0f * (float)M_PI * u2);
}

/* ---------- cognitive network model ---------------------------------- */

typedef struct {
    float su_pos[N_SU][2];
    float pu_pos[N_PU][2];
    float adv_pos[2];
    int   pu_active[N_PU];
    int   pu_ch[N_PU];
    float channel_gain[N_SU][N_CH];
} CognitiveNetwork;

static void net_init(CognitiveNetwork *net, int seed) {
    srand(seed);
    for (int i = 0; i < N_SU; i++) {
        net->su_pos[i][0] = randf() * 1000;
        net->su_pos[i][1] = randf() * 1000;
    }
    for (int i = 0; i < N_PU; i++) {
        net->pu_pos[i][0] = randf() * 1000;
        net->pu_pos[i][1] = randf() * 1000;
        net->pu_active[i] = rand() % 2;
        net->pu_ch[i] = rand() % N_CH;
    }
    net->adv_pos[0] = randf() * 1000;
    net->adv_pos[1] = randf() * 1000;

    for (int su = 0; su < N_SU; su++)
        for (int ch = 0; ch < N_CH; ch++) {
            float d = sqrtf(powf(net->su_pos[su][0] - net->pu_pos[0][0], 2) +
                            powf(net->su_pos[su][1] - net->pu_pos[0][1], 2));
            float pl = fmaxf(1.0f, powf(d, 3.5f));
            float fading = -logf(1.0f - randf() + 1e-10f); /* exponential */
            net->channel_gain[su][ch] = 1.0f / (pl * fading + 1.0f);
        }
}

/* ---------- evaluation ----------------------------------------------- */

static void evaluate(CognitiveNetwork *net, float *powers, int *channels,
                     float *resilience, float *covertness) {
    float throughput = 0;
    float det_prob = 0;

    for (int su = 0; su < N_SU; su++) {
        float pwr = powers[su] * SU_PWR_DBM;
        float gain = net->channel_gain[su][channels[su]];
        float signal = pwr * gain;

        float interference = 0;
        for (int pu = 0; pu < N_PU; pu++) {
            if (net->pu_active[pu] && net->pu_ch[pu] == channels[su]) {
                float d = sqrtf(powf(net->su_pos[su][0] - net->pu_pos[pu][0], 2) +
                                powf(net->su_pos[su][1] - net->pu_pos[pu][1], 2));
                interference += PU_TX_POWER_DBM / fmaxf(1, powf(d, 3.5f));
            }
        }

        float jam = 0;
        float d_adv = sqrtf(powf(net->su_pos[su][0] - net->adv_pos[0], 2) +
                            powf(net->su_pos[su][1] - net->adv_pos[1], 2));
        jam = 40.0f / fmaxf(1.0f, powf(d_adv, 3.0f));

        float noise = powf(10.0f, NOISE_DBM_HZ / 10.0f) * BW;
        float sinr = signal / (noise + interference + jam + 1e-30f);

        if (sinr > 0.01f)
            throughput += BW * log2f(1 + sinr);

        /* Detection probability */
        float snr_adv = (powers[su] * SU_PWR_DBM /
                        fmaxf(1.0f, powf(d_adv, 2.0f)) * 1e3f) /
                       (powf(10.0f, NOISE_DBM_HZ / 10.0f) * BW * 1000 + 1e-30f);
        float pd = 1.0f - expf(-snr_adv * 10.0f);
        if (pd > det_prob) det_prob = pd;
    }

    *resilience = fminf(1.0f, throughput / (N_SU * BW * 5.0f));
    *covertness = 1.0f - det_prob;
}

/* ---------- NSGA-II simplified --------------------------------------- */

typedef struct { float powers[N_SU]; int channels[N_SU]; float res, cov; } Individual;

static int dominates(float r1, float c1, float r2, float c2) {
    return r1 >= r2 && c1 >= c2 && (r1 > r2 || c1 > c2);
}

static void nsga2(CognitiveNetwork *net, Individual *front, int *n_front) {
    Individual pop[POP_SIZE];
    for (int i = 0; i < POP_SIZE; i++) {
        for (int j = 0; j < N_SU; j++) {
            pop[i].powers[j] = 0.1f + 0.9f * randf();
            pop[i].channels[j] = rand() % N_CH;
        }
        evaluate(net, pop[i].powers, pop[i].channels, &pop[i].res, &pop[i].cov);
    }

    for (int gen = 0; gen < N_GEN; gen++) {
        /* simple crowding sort: rank by sum */
        for (int i = 0; i < POP_SIZE; i++)
            for (int j = i+1; j < POP_SIZE; j++)
                if (pop[i].res + pop[i].cov < pop[j].res + pop[j].cov) {
                    Individual t = pop[i]; pop[i] = pop[j]; pop[j] = t;
                }

        /* offspring: crossover */
        Individual off[POP_SIZE];
        for (int i = 0; i < POP_SIZE; i++) {
            int p1 = rand() % POP_SIZE, p2 = rand() % POP_SIZE;
            for (int j = 0; j < N_SU; j++) {
                off[i].powers[j] = (pop[p1].powers[j] + pop[p2].powers[j]) / 2 +
                                   randn(0, 0.1f);
                if (off[i].powers[j] < 0.1f) off[i].powers[j] = 0.1f;
                if (off[i].powers[j] > 1.0f) off[i].powers[j] = 1.0f;
                off[i].channels[j] = (rand() % 2) ? pop[p1].channels[j] :
                                                     pop[p2].channels[j];
            }
            evaluate(net, off[i].powers, off[i].channels, &off[i].res, &off[i].cov);
        }

        /* elitist selection */
        Individual combined[POP_SIZE * 2];
        int n_comb = 0;
        for (int i = 0; i < POP_SIZE; i++) combined[n_comb++] = pop[i];
        for (int i = 0; i < POP_SIZE; i++) combined[n_comb++] = off[i];

        /* sort by domination count */
        int dom_count[POP_SIZE*2];
        for (int i = 0; i < n_comb; i++) {
            dom_count[i] = 0;
            for (int j = 0; j < n_comb; j++)
                if (i != j && dominates(combined[j].res, combined[j].cov,
                                        combined[i].res, combined[i].cov))
                    dom_count[i]++;
        }
        for (int i = 0; i < n_comb; i++)
            for (int j = i+1; j < n_comb; j++)
                if (dom_count[i] > dom_count[j]) {
                    int td = dom_count[i]; dom_count[i] = dom_count[j]; dom_count[j] = td;
                    Individual ti = combined[i]; combined[i] = combined[j]; combined[j] = ti;
                }

        for (int i = 0; i < POP_SIZE; i++) pop[i] = combined[i];
    }

    /* extract non-dominated front */
    *n_front = 0;
    for (int i = 0; i < POP_SIZE; i++) {
        int dominated = 0;
        for (int j = 0; j < POP_SIZE; j++)
            if (i != j && dominates(pop[j].res, pop[j].cov, pop[i].res, pop[i].cov))
                { dominated = 1; break; }
        if (!dominated) front[(*n_front)++] = pop[i];
    }
}

/* ---------- main ------------------------------------------------------ */

int main(void) {
    srand(time(0));
    CognitiveNetwork net;
    net_init(&net, 42);

    Individual front[POP_SIZE];
    int n_front = 0;
    nsga2(&net, front, &n_front);

    printf("MRC Kernel: Cognitive Network Optimization\n");
    printf("SUs=%d PUs=%d Channels=%d\n\n", N_SU, N_PU, N_CH);
    printf("Pareto Front (%d solutions):\n", n_front);
    printf("  %10s  %10s  %10s\n", "Resilience", "Covertness", "Sum");
    printf("  " "-----------" "  " "-----------" "  " "-----------" "\n");
    for (int i = 0; i < n_front && i < 10; i++)
        printf("  %10.4f  %10.4f  %10.4f\n",
               front[i].res, front[i].cov, front[i].res + front[i].cov);

    return 0;
}
