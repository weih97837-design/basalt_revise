// tests/models/qwen4exp/kernels/moe_extra_test.cpp - the top-k experiment's weights (router_top10.hpp, header only)
#include "basalt/models/qwen4exp/kernels/router_top10.hpp"

#include <cmath>
#include <cstdio>

using basalt::kernels::moe_extra_weights;

static int g_fail = 0;

#define CHECK(cond, msg)                                                              \
  do {                                                                                \
    if (!(cond)) {                                                                    \
      std::printf("FAIL: %s (line %d)\n", (msg), __LINE__);                           \
      ++g_fail;                                                                       \
    }                                                                                 \
  } while (0)

static bool near(float a, float b) { return std::fabs(a - b) <= 1e-6f * (1.0f + std::fabs(b)); }

// ten probabilities best first, renormalised over all ten as the router does
static void ten(float* w, float* p) {
  const float raw[10] = {0.30f, 0.20f, 0.12f, 0.10f, 0.08f, 0.06f, 0.05f, 0.04f, 0.03f, 0.02f};
  float s = 0.0f;
  for (int i = 0; i < 10; ++i) s += raw[i];
  for (int i = 0; i < 10; ++i) { p[i] = raw[i]; w[i] = raw[i] / s; }
}

static void test_off() {
  float w[10], p[10], keep[10];
  ten(w, p);
  for (int i = 0; i < 10; ++i) keep[i] = w[i];
  moe_extra_weights(w, 10, 8, -1.0f);   // no lambda: the plain top-10
  for (int i = 0; i < 10; ++i) CHECK(w[i] == keep[i], "a negative lambda leaves the weights");
  moe_extra_weights(w, 8, 8, 0.5f);     // no extra picks
  for (int i = 0; i < 8; ++i) CHECK(w[i] == keep[i], "k equal to the model's own count leaves the weights");
}

static void test_split() {
  float w[10], p[10];
  ten(w, p);
  moe_extra_weights(w, 10, 8, 0.1f);
  float own = 0.0f, extra = 0.0f, s8 = 0.0f, sx = 0.0f;
  for (int i = 0; i < 8; ++i) { own += w[i]; s8 += p[i]; }
  for (int i = 8; i < 10; ++i) { extra += w[i]; sx += p[i]; }
  CHECK(near(own, 1.0f), "the model's own picks sum to 1 again");
  CHECK(near(extra, 0.1f), "the extra picks sum to lambda");
  for (int i = 0; i < 8; ++i) CHECK(near(w[i], p[i] / s8), "the own picks are the model's top-8 renormalisation");
  for (int i = 8; i < 10; ++i) CHECK(near(w[i], 0.1f * p[i] / sx), "the extras keep their ratio");
}

static void test_zero_lambda() {
  float w[10], p[10];
  ten(w, p);
  moe_extra_weights(w, 10, 8, 0.0f);   // the unmodified model, with two experts that count for nothing
  CHECK(w[8] == 0.0f && w[9] == 0.0f, "lambda 0 gives the extras no weight");
  float s8 = 0.0f;
  for (int i = 0; i < 8; ++i) s8 += p[i];
  for (int i = 0; i < 8; ++i) CHECK(near(w[i], p[i] / s8), "lambda 0 is the model's own top-8");
}

static void test_empty_tail() {
  float w[10] = {0.5f, 0.3f, 0.2f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  moe_extra_weights(w, 10, 8, 0.2f);
  for (int i = 0; i < 10; ++i) CHECK(std::isfinite(w[i]), "no NaN when the extra picks carry nothing");
  CHECK(w[8] == 0.0f && w[9] == 0.0f, "and they stay zero");
}

int main() {
  test_off();
  test_split();
  test_zero_lambda();
  test_empty_tail();
  if (g_fail == 0) std::printf("OK\n");
  return g_fail == 0 ? 0 : 1;
}
