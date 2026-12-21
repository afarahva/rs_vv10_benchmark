/*
 * The sums behind the VV10 energy and potential at every grid point, over the
 * pairs closer than one cutoff. Written for speed, for time_split.py; the
 * routines of pair_sums.c sort the pairs by distance instead.
 *
 * VV10 kernel:      Phi    = -3/2 / [g g' (g + g')],   g = w0 R^2 + kappa
 * long-range model: Phi_LR = -3/2 / [w0 w0' (w0 + w0') (R^2 + c^2)^3]
 *
 * Build:
 *     gcc -O3 -march=native -fopenmp -shared -fPIC timed_sums.c -o libtimed_sums.so -lm
 */
#include <stdlib.h>
#include <math.h>

/*
 * Adds to sums[0..2] the kernel sums of one point over the points j0..j1-1 that
 * are closer than the cutoff, and to sums[3] their number. The point has
 * (w0i, kappai) and sits at (xi, yi, zi).
 */
static void add_kernel(double *sums, double xi, double yi, double zi,
                       double w0i, double kappai, double cutoff2,
                       const double *x, const double *y, const double *z,
                       const double *q, const double *w0, const double *kappa,
                       int j0, int j1)
{
        double f = 0;
        double u = 0;
        double w = 0;
        double count = 0;
        int j;

#pragma omp simd reduction(+:f,u,w,count)
        for (j = j0; j < j1; j++) {
                const double dx = x[j] - xi;
                const double dy = y[j] - yi;
                const double dz = z[j] - zi;
                const double rr = dx*dx + dy*dy + dz*dz;
                const double inside = (rr < cutoff2) ? 1. : 0.;
                const double gi = w0i * rr + kappai;
                const double gj = w0[j] * rr + kappa[j];
                const double gt = gi + gj;
                // One division: 1/gi + 1/gt = gj (gi + gt) / (gi gj gt)
                const double inv = inside / (gi * gj * gt);
                const double t = q[j] * inv;
                const double s = t * gj * (gi + gt) * inv;
                f += t;
                u += s;
                w += s * rr;
                count += inside;
        }
        sums[0] += f;
        sums[1] += u;
        sums[2] += w;
        sums[3] += count;
}

/*
 * The same, and to sums[4..6] the sums of the model: pa and pb are its
 * prefactors p_ij and p_ij [1/w0_i + 1/(w0_i + w0_j)] for this point.
 */
static void add_kernel_and_model(double *sums, double xi, double yi, double zi,
                                 double w0i, double kappai, double cutoff2, double c2,
                                 const double *x, const double *y, const double *z,
                                 const double *q, const double *w0, const double *kappa,
                                 const double *pa, const double *pb, int j0, int j1)
{
        double f = 0;
        double u = 0;
        double w = 0;
        double count = 0;
        double a = 0;
        double b = 0;
        double d = 0;
        int j;

#pragma omp simd reduction(+:f,u,w,count,a,b,d)
        for (j = j0; j < j1; j++) {
                const double dx = x[j] - xi;
                const double dy = y[j] - yi;
                const double dz = z[j] - zi;
                const double rr = dx*dx + dy*dy + dz*dz;
                const double inside = (rr < cutoff2) ? 1. : 0.;
                const double gi = w0i * rr + kappai;
                const double gj = w0[j] * rr + kappa[j];
                const double gt = gi + gj;
                const double inv = inside / (gi * gj * gt);
                const double t = q[j] * inv;
                const double s = t * gj * (gi + gt) * inv;
                const double invm = 1. / (rr + c2);
                const double cube = inside * invm * invm * invm;
                f += t;
                u += s;
                w += s * rr;
                count += inside;
                a += pa[j] * cube;
                b += pb[j] * cube;
                d += pa[j] * cube * invm;
        }
        sums[0] += f;
        sums[1] += u;
        sums[2] += w;
        sums[3] += count;
        sums[4] += a;
        sums[5] += b;
        sums[6] += d;
}

/*
 * For every point i, over the pairs (i, j) with R < cutoff:
 *
 * full[3*i + 0]   sum_j q_j / [g_i g_j (g_i + g_j)]
 * full[3*i + 1]   sum_j q_j / [g_i g_j (g_i + g_j)] [1/g_i + 1/(g_i + g_j)]
 * full[3*i + 2]   the same times R^2
 *
 * and, if with_model, for the model with p_ij = q_j / [w0_i w0_j (w0_i + w0_j)]:
 *
 * model[3*i + 0]   sum_j p_ij / (R^2 + c^2)^3
 * model[3*i + 1]   sum_j p_ij [1/w0_i + 1/(w0_i + w0_j)] / (R^2 + c^2)^3
 * model[3*i + 2]   sum_j p_ij / (R^2 + c^2)^4
 *
 * A pair is a point i of the cell and a point j displaced by one of the
 * lattice vectors in shifts, which has to hold both L and -L. The points of
 * the cell lie inside the sphere (centre, radius). They are sorted into blocks
 * of neighbouring points: block b holds the points block_start[b] to
 * block_start[b+1]-1, inside the sphere (block_centre, block_radius). A cell or
 * a block that is out of range of point i is skipped as a whole.
 *
 * npairs[0] is the number of pairs with R < cutoff, npairs[1] the number of
 * pairs the routine evaluated.
 */
void point_sums_within(double *full, double *model, double *npairs,
                       double *x, double *y, double *z,
                       double *q, double *w0, double *kappa, int npoints,
                       int *block_start, double *block_centre, double *block_radius,
                       int nblocks, double *shifts, int nshifts,
                       double cutoff, double c2, int with_model,
                       double *centre, double radius)
{
        const double cutoff2 = cutoff * cutoff;
        double pairs_inside = 0;
        double pairs_visited = 0;

#pragma omp parallel reduction(+:pairs_inside,pairs_visited)
{
        double *pa = malloc(sizeof(double) * npoints);
        double *pb = malloc(sizeof(double) * npoints);
        double sums[7];
        int i, j, s, b, n;

#pragma omp for schedule(dynamic, 4)
        for (i = 0; i < npoints; i++) {
                const double w0i = w0[i];
                const double kappai = kappa[i];

                for (n = 0; n < 7; n++) {
                        sums[n] = 0;
                }
                if (with_model) {
                        // The model's prefactors do not depend on the lattice vector
                        for (j = 0; j < npoints; j++) {
                                pa[j] = q[j] / (w0i * w0[j] * (w0i + w0[j]));
                                pb[j] = pa[j] * (1. / w0i + 1. / (w0i + w0[j]));
                        }
                }

                for (s = 0; s < nshifts; s++) {
                        // Point i seen from the displaced cell
                        const double xi = x[i] - shifts[3*s];
                        const double yi = y[i] - shifts[3*s+1];
                        const double zi = z[i] - shifts[3*s+2];
                        const double cx = centre[0] - xi;
                        const double cy = centre[1] - yi;
                        const double cz = centre[2] - zi;
                        const double distance = sqrt(cx*cx + cy*cy + cz*cz);
                        if (distance - radius >= cutoff) {
                                continue;
                        }

                        if (distance + radius < cutoff) {
                                // Every point of the cell is in range
                                pairs_visited += npoints;
                                if (with_model) {
                                        add_kernel_and_model(sums, xi, yi, zi, w0i, kappai,
                                                             cutoff2, c2, x, y, z, q, w0, kappa,
                                                             pa, pb, 0, npoints);
                                } else {
                                        add_kernel(sums, xi, yi, zi, w0i, kappai, cutoff2,
                                                   x, y, z, q, w0, kappa, 0, npoints);
                                }
                                continue;
                        }

                        for (b = 0; b < nblocks; b++) {
                                const double bx = block_centre[3*b] - xi;
                                const double by = block_centre[3*b+1] - yi;
                                const double bz = block_centre[3*b+2] - zi;
                                const double reach = cutoff + block_radius[b];
                                if (bx*bx + by*by + bz*bz >= reach * reach) {
                                        continue;
                                }
                                pairs_visited += block_start[b+1] - block_start[b];
                                if (with_model) {
                                        add_kernel_and_model(sums, xi, yi, zi, w0i, kappai,
                                                             cutoff2, c2, x, y, z, q, w0, kappa,
                                                             pa, pb, block_start[b],
                                                             block_start[b+1]);
                                } else {
                                        add_kernel(sums, xi, yi, zi, w0i, kappai, cutoff2,
                                                   x, y, z, q, w0, kappa, block_start[b],
                                                   block_start[b+1]);
                                }
                        }
                }

                full[3*i] = sums[0];
                full[3*i+1] = sums[1];
                full[3*i+2] = sums[2];
                pairs_inside += sums[3];
                if (with_model) {
                        model[3*i] = sums[4];
                        model[3*i+1] = sums[5];
                        model[3*i+2] = sums[6];
                }
        }
        free(pa);
        free(pb);
}
        npairs[0] = pairs_inside;
        npairs[1] = pairs_visited;
}
