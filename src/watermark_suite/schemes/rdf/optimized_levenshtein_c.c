#include <float.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifndef INFINITY
#define INFINITY (1.0f / 0.0f)
#endif

// Helper for min of 3
static inline float min3(float a, float b, float c) {
  float m = a;
  if (b < m) m = b;
  if (c < m) m = c;
  return m;
}

// Inner kernel for Levenshtein distance calculation
// tokens: array of token ids
// token_start_idx: 'i' in the loop, starting position in tokens
// k: window size
// cost_lookup: precomputed costs [m][n]
// start_row: 'j' in the loop, row shift
// n_total_rows: 'n'
// gamma: cost parameter
// A_buffer: pre-allocated working buffer of size (k+1)*(k+1)
static inline float _levenshtein_c_kernel(int token_start_idx, int k,
                                          const float* cost_lookup,
                                          int start_row, int n_total_rows,
                                          float gamma, float* A_buffer) {
  int i, j;
  float cost;
  int row_width = k + 1;

  // Fill buffer
  // A_buffer represents the matrix A where A[i][j] is distance between prefix
  // of length i and prefix of length j

  for (i = 0; i <= k; i++) {
    for (j = 0; j <= k; j++) {
      if (i == 0) {
        A_buffer[i * row_width + j] = (float)j * gamma;
      } else if (j == 0) {
        A_buffer[i * row_width + j] = (float)i * gamma;
      } else {
        // Logic:
        // cost = log(1 - xi[(start_row + j - 1) % n, tokens[token_start_idx + i
        // - 1]]) We look it up in cost_lookup[token_idx][row_idx]

        int row_idx = (start_row + j - 1) % n_total_rows;
        // token_idx relative to 'tokens' array is (token_start_idx + i - 1)
        int token_absolute_idx = token_start_idx + i - 1;

        // Lookup from precomputed table
        // Table shape: [int m][int n]
        // cost = cost_lookup[token_absolute_idx * n_total_rows + row_idx]
        cost = cost_lookup[token_absolute_idx * n_total_rows + row_idx];

        // min(insert, delete, substitute)
        float val_ins = A_buffer[(i - 1) * row_width + j] + gamma;
        float val_del = A_buffer[i * row_width + j - 1] + gamma;
        float val_sub = A_buffer[(i - 1) * row_width + (j - 1)] + cost;

        A_buffer[i * row_width + j] = min3(val_ins, val_del, val_sub);
      }
    }
  }

  return A_buffer[k * row_width + k];
}

// Main detection function
// m: length of tokens
// n: height of xi
// k: window size
// vocab_size: width of xi
float detect_c(const int64_t* tokens, int m, int n, int k, const float* xi,
               int vocab_size, float gamma) {
  if (k > m) return INFINITY;

  int total_runs = m - k + 1;
  int64_t total_iters = (int64_t)total_runs * n;

  // 1. Precompute costs to avoid random access to large 'xi' and repeated logf
  // calls cost_lookup size: m * n. Typical: 256 * 256 * 4 bytes = 256 KB (Fits
  // directly in L2 Cache)
  float* cost_lookup = (float*)malloc((size_t)m * n * sizeof(float));
  if (cost_lookup == NULL) return INFINITY;

// Parallel precomputation
// This handles the random access to 'xi' (50MB+) in a much more controlled way
// (linear over tokens)
#pragma omp parallel for schedule(static)
  for (int64_t idx = 0; idx < (int64_t)m * n; idx++) {
    int t_idx = idx / n;
    int r_idx = idx % n;

    int64_t token_val = tokens[t_idx];
    float xi_val = xi[r_idx * vocab_size + token_val];
    cost_lookup[idx] = logf(1.0f - xi_val);
  }

  float global_min = INFINITY;

// 2. Run Levenshtein kernels (CPU Bound, Cache Friendly)
#pragma omp parallel
  {
    // Allocate thread-local buffer
    // (k+1)*(k+1) floats. Typical: 256*256*4 = 256 KB.
    float* A_buffer = (float*)malloc((size_t)(k + 1) * (k + 1) * sizeof(float));
    float local_min = INFINITY;

    if (A_buffer != NULL) {
#pragma omp for schedule(static) nowait
      for (int64_t idx = 0; idx < total_iters; idx++) {
        int i = (int)(idx / n);  // window start index
        int j = (int)(idx % n);  // xi row shift

        float val =
            _levenshtein_c_kernel(i, k, cost_lookup, j, n, gamma, A_buffer);

        if (val < local_min) {
          local_min = val;
        }
      }

      free(A_buffer);
    } else {
      fprintf(stderr, "Malloc failed in thread %d\n", omp_get_thread_num());
    }

// Accumulate local_min into global_min safely
#pragma omp critical
    {
      if (local_min < global_min) {
        global_min = local_min;
      }
    }
  }

  free(cost_lookup);

  return global_min;
}
