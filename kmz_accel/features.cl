#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

// PCG64 draws arrive in the same order as the CPU implementation.
__kernel void fourier(__global const double *signals, __global const double *weights,
                      __global double2 *features, uint inputs, uint pairs) {
    size_t j = get_global_id(0);
    size_t month = get_global_id(1);
    double phase = 0.;
    for (uint k = 0; k < inputs; ++k)
        phase = fma(signals[month * inputs + k], weights[k * pairs + j], phase);
    double cosine;
    double sine = sincos(2. * phase, &cosine);
    features[month * pairs + j] = (double2)(cosine, sine);
}

// Figure 11 fixes the training window at 12 months. The CPU solver reanchors
// its rolling sums every 100 observations to limit accumulated rounding error.
__kernel void inverse_sd(__global const double *features, __global double *scale,
                         uint months, uint columns) {
    uint j = get_global_id(0);
    double sum = 0., sumsq = 0.;
    for (uint m = 0; m < months - 12; ++m) {
        if (m % 100 == 0) {
            sum = 0.;
            sumsq = 0.;
            for (uint t = 0; t < 12; ++t) {
                double value = features[(m + t) * columns + j];
                sum += value;
                sumsq += value * value;
            }
        }
        double variance = (sumsq - sum * sum / 12.) / 11.;
        if (variance <= 0.) {
            double mean = 0.;
            for (uint t = 0; t < 12; ++t)
                mean += features[(m + t) * columns + j];
            mean /= 12.;
            double centered_squares = 0.;
            for (uint t = 0; t < 12; ++t) {
                double delta = features[(m + t) * columns + j] - mean;
                centered_squares += delta * delta;
            }
            variance = centered_squares / 11.;
        }
        scale[m * columns + j] = 1. / sqrt(variance);
        double old = features[m * columns + j];
        double next = features[(m + 12) * columns + j];
        sum += next - old;
        sumsq += next * next - old * old;
    }
}

// The 12 training rows plus the test row give a symmetric 13 x 13 Gram.
// Each group owns one of the ten lower-triangular 4 x 4 tiles for a month.
// A lane accumulates 16 inner products while reusing the scaled feature values.
__kernel void window_grams(__global const double *features, __global const double *scale,
                           __global double *out, uint columns) {
    int month = get_group_id(1), tile = get_group_id(0), lane = get_local_id(0);
    int tile_row = tile < 1 ? 0 : (tile < 3 ? 1 : (tile < 6 ? 2 : 3));
    int col0 = 4 * (tile - tile_row * (tile_row + 1) / 2);
    int row0 = 4 * tile_row;
    double accum[16] = {0};
    for (int j = lane; j < columns; j += 64) {
        double inv = scale[month * columns + j], left[4], right[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            left[i] = features[(month + min(row0 + i, 12)) * columns + j] * inv;
            right[i] = features[(month + min(col0 + i, 12)) * columns + j] * inv;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                accum[4 * i + k] = fma(left[i], right[k], accum[4 * i + k]);
        }
    }
    __local double partial[16 * 64];
    #pragma unroll
    for (int k = 0; k < 16; ++k)
        partial[k * 64 + lane] = accum[k];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 16) {
        int row = row0 + lane / 4, col = col0 + lane % 4;
        if (row < 13 && col <= row) {
            double entry = 0.;
            #pragma unroll
            for (int k = 0; k < 64; ++k)
                entry += partial[lane * 64 + k];
            out[(month * 13 + row) * 13 + col] = entry;
            if (col != row)
                out[(month * 13 + col) * 13 + row] = entry;
        }
    }
}
