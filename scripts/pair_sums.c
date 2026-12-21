/*
 * Pair sums of the VV10 kernel over a lattice, sorted by pair distance.
 * Used by split_benchmark.py (energy) and potential_benchmark.py (potential).
 *
 * VV10 kernel:      Phi    = -3/2 / [g g' (g + g')],   g = w0 R^2 + kappa
 * long-range model: Phi_LR = -3/2 / [w0 w0' (w0 + w0') (R^2 + c^2)^3]
 *
 * Build:
 *     gcc -O3 -march=native -fopenmp -shared -fPIC pair_sums.c -o libpair_sums.so -lm
 */
#include <stdlib.h>
#include <math.h>

#define CHUNK 256

/*
 * hist_full[b]              sum of q_i q_j Phi(R) over the pairs with R in bin b
 * hist_model[m*(nbins+1)+b] the same for Phi_LR with c^2 = c2[m]
 *
 * A pair is a point i of the cell and a point j displaced by one of the
 * lattice vectors in shifts, R = |r_j + shift - r_i|. Bin b covers
 * [b*bin_width, (b+1)*bin_width); bin nbins collects every longer pair.
 * Each lattice vector is counted shift_factors[s] times, which lets the caller
 * pass only one of L and -L. q is the density times the grid weight.
 * The points of the cell lie inside the sphere (centre, radius).
 * hist_model is complete only for its first model_nbins bins: the model is
 * skipped for the cells that lie entirely beyond them.
 */
void binned_pair_sums(double *hist_full, double *hist_model,
                      double *x, double *y, double *z,
                      double *q, double *w0, double *kappa, int npoints,
                      double *shifts, double *shift_factors, int nshifts,
                      double *c2, int nc2, double bin_width, int nbins, int model_nbins,
                      double *centre, double radius)
{
        const int nhist = nbins + 1;
        const double inv_width = 1. / bin_width;
        const double rmax = nbins * bin_width;
        const double model_rmax = model_nbins * bin_width;
        int b, m;

        for (b = 0; b < nhist; b++) {
                hist_full[b] = 0;
        }
        for (b = 0; b < nhist * nc2; b++) {
                hist_model[b] = 0;
        }

#pragma omp parallel private(b, m)
{
        double *local_full = calloc(nhist, sizeof(double));
        double *local_model = calloc(nhist * nc2, sizeof(double));
        double *prefactor = malloc(sizeof(double) * npoints);
        double r2[CHUNK];
        double value[CHUNK];
        int bin[CHUNK];
        int i, j, k, s, j0, nj;

#pragma omp for schedule(dynamic, 4)
        for (i = 0; i < npoints; i++) {
                const double qi = q[i];
                const double w0i = w0[i];
                const double kappai = kappa[i];

                // The model's prefactor does not depend on the lattice vector
                for (j = 0; j < npoints; j++) {
                        prefactor[j] = -1.5 * qi * q[j] / (w0i * w0[j] * (w0i + w0[j]));
                }

                for (s = 0; s < nshifts; s++) {
                        // Point i seen from the displaced cell
                        const double xi = x[i] - shifts[3*s];
                        const double yi = y[i] - shifts[3*s+1];
                        const double zi = z[i] - shifts[3*s+2];
                        const double factor = shift_factors[s];

                        // Skip the cell when none of its points is in range
                        const double cx = centre[0] - xi;
                        const double cy = centre[1] - yi;
                        const double cz = centre[2] - zi;
                        const double nearest = sqrt(cx*cx + cy*cy + cz*cz) - radius;
                        if (nearest >= rmax) {
                                continue;
                        }
                        const int with_model = (nearest < model_rmax);

                        for (j0 = 0; j0 < npoints; j0 += CHUNK) {
                                nj = npoints - j0;
                                if (nj > CHUNK) {
                                        nj = CHUNK;
                                }

                                for (k = 0; k < nj; k++) {
                                        const double dx = x[j0+k] - xi;
                                        const double dy = y[j0+k] - yi;
                                        const double dz = z[j0+k] - zi;
                                        const double rr = dx*dx + dy*dy + dz*dz;
                                        const double gi = w0i * rr + kappai;
                                        const double gj = w0[j0+k] * rr + kappa[j0+k];
                                        r2[k] = rr;
                                        value[k] = -1.5 * factor * qi * q[j0+k]
                                                 / (gi * gj * (gi + gj));
                                }
                                for (k = 0; k < nj; k++) {
                                        b = (int)(sqrt(r2[k]) * inv_width);
                                        if (b > nbins) {
                                                b = nbins;
                                        }
                                        bin[k] = b;
                                        local_full[b] += value[k];
                                }
                                if (!with_model) {
                                        continue;
                                }

                                for (m = 0; m < nc2; m++) {
                                        const double c2m = c2[m];
                                        double *model = local_model + m * nhist;
                                        for (k = 0; k < nj; k++) {
                                                const double t = 1. / (r2[k] + c2m);
                                                value[k] = factor * prefactor[j0+k] * t * t * t;
                                        }
                                        for (k = 0; k < nj; k++) {
                                                model[bin[k]] += value[k];
                                        }
                                }
                        }
                }
        }

#pragma omp critical
{
        for (b = 0; b < nhist; b++) {
                hist_full[b] += local_full[b];
        }
        for (b = 0; b < nhist * nc2; b++) {
                hist_model[b] += local_model[b];
        }
}
        free(local_full);
        free(local_model);
        free(prefactor);
}
}

/*
 * What the lattice sum of Phi leaves out beyond a radius, with the far
 * lattice replaced by a continuum:
 *
 * tails[r] = sum_ij q_i q_j int_{R > radii[r]} Phi_ij(R) d^3R
 *
 * With u = 1/R the integral is
 *     4 pi P_ij int_0^{1/radius} u^2 / [(1 + a_i u^2)(1 + a_j u^2)(1 + a_ij u^2)] du
 * where a = kappa/w0, a_ij = (kappa_i + kappa_j)/(w0_i + w0_j) and
 * P_ij = -3/2 q_i q_j / [w0_i w0_j (w0_i + w0_j)]. It is evaluated with the
 * quadrature (nodes, node_weights) of the interval (0, 1).
 *
 * moments[0] = sum_ij P_ij
 * moments[1] = sum_ij P_ij (a_i + a_j + a_ij)
 */
void continuum_tails(double *tails, double *moments,
                     double *q, double *w0, double *kappa, int npoints,
                     double *radii, int nradii,
                     double *nodes, double *node_weights, int nnodes)
{
        const double four_pi = 4. * M_PI;
        int r;

        for (r = 0; r < nradii; r++) {
                tails[r] = 0;
        }
        moments[0] = 0;
        moments[1] = 0;

#pragma omp parallel private(r)
{
        double *local_tails = calloc(nradii, sizeof(double));
        double *prefactor = malloc(sizeof(double) * npoints);
        double *aj = malloc(sizeof(double) * npoints);
        double *aij = malloc(sizeof(double) * npoints);
        double moment0 = 0;
        double moment1 = 0;
        int i, j, t;

#pragma omp for schedule(dynamic, 4)
        for (i = 0; i < npoints; i++) {
                const double ai = kappa[i] / w0[i];

                // The pair (i, j) stands for (j, i) as well
                for (j = i; j < npoints; j++) {
                        double p = -1.5 * q[i] * q[j] / (w0[i] * w0[j] * (w0[i] + w0[j]));
                        if (j > i) {
                                p *= 2;
                        }
                        prefactor[j] = p;
                        aj[j] = kappa[j] / w0[j];
                        aij[j] = (kappa[i] + kappa[j]) / (w0[i] + w0[j]);
                        moment0 += p;
                        moment1 += p * (ai + aj[j] + aij[j]);
                }

                for (r = 0; r < nradii; r++) {
                        const double inv_radius = 1. / radii[r];
                        for (t = 0; t < nnodes; t++) {
                                const double u = nodes[t] * inv_radius;
                                const double u2 = u * u;
                                const double weight = four_pi * node_weights[t] * inv_radius * u2;
                                double sum = 0;
                                for (j = i; j < npoints; j++) {
                                        sum += prefactor[j] / ((1. + ai * u2) * (1. + aj[j] * u2)
                                                               * (1. + aij[j] * u2));
                                }
                                local_tails[r] += weight * sum;
                        }
                }
        }

#pragma omp critical
{
        for (r = 0; r < nradii; r++) {
                tails[r] += local_tails[r];
        }
        moments[0] += moment0;
        moments[1] += moment1;
}
        free(local_tails);
        free(prefactor);
        free(aj);
        free(aij);
}
}

/*
 * The sums behind the VV10 potential at every point i, sorted by pair distance.
 * For the pairs (i, j) with R in bin b:
 *
 * full[(3*i + 0)*nhist + b]   sum_j q_j / [g_i g_j (g_i + g_j)]
 * full[(3*i + 1)*nhist + b]   sum_j q_j / [g_i g_j (g_i + g_j)] [1/g_i + 1/(g_i + g_j)]
 * full[(3*i + 2)*nhist + b]   the same times R^2
 *
 * and for the model with c^2 = c2[m], p_ij = q_j / [w0_i w0_j (w0_i + w0_j)]:
 *
 * model[(3*(nc2*i + m) + 0)*model_nhist + b]   sum_j p_ij / (R^2 + c^2)^3
 * model[(3*(nc2*i + m) + 1)*model_nhist + b]   sum_j p_ij [1/w0_i + 1/(w0_i + w0_j)]
 *                                                    / (R^2 + c^2)^3
 * model[(3*(nc2*i + m) + 2)*model_nhist + b]   sum_j p_ij / (R^2 + c^2)^4
 *
 * nhist = nbins + 1 and model_nhist = model_nbins + 1. The last bin of full
 * collects the pairs beyond the range; the last bin of model is not complete.
 * Every lattice vector in shifts is counted once, so the list has to hold both
 * L and -L. The points of the cell lie inside the sphere (centre, radius).
 */
void binned_point_sums(double *full, double *model,
                       double *x, double *y, double *z,
                       double *q, double *w0, double *kappa, int npoints,
                       double *shifts, int nshifts,
                       double *c2, int nc2, double bin_width, int nbins, int model_nbins,
                       double *centre, double radius)
{
        const size_t nhist = nbins + 1;
        const size_t model_nhist = model_nbins + 1;
        const double inv_width = 1. / bin_width;
        const double rmax = nbins * bin_width;
        const double model_rmax = model_nbins * bin_width;

#pragma omp parallel
{
        double *pa = malloc(sizeof(double) * npoints);
        double *pb = malloc(sizeof(double) * npoints);
        double r2[CHUNK];
        double t[CHUNK];
        double u[CHUNK];
        double cube[CHUNK];
        double fourth[CHUNK];
        int bin[CHUNK];
        int i, j, k, m, s, b, j0, nj;
        size_t n;

#pragma omp for schedule(dynamic, 4)
        for (i = 0; i < npoints; i++) {
                const double w0i = w0[i];
                const double kappai = kappa[i];
                // Rows of point i; no other thread writes to them
                double *fi = full + 3 * nhist * i;
                double *ui = fi + nhist;
                double *wi = ui + nhist;
                double *model_i = model + 3 * model_nhist * nc2 * i;

                for (n = 0; n < 3 * nhist; n++) {
                        fi[n] = 0;
                }
                for (n = 0; n < 3 * model_nhist * nc2; n++) {
                        model_i[n] = 0;
                }

                // The model's prefactors do not depend on the lattice vector
                for (j = 0; j < npoints; j++) {
                        pa[j] = q[j] / (w0i * w0[j] * (w0i + w0[j]));
                        pb[j] = pa[j] * (1. / w0i + 1. / (w0i + w0[j]));
                }

                for (s = 0; s < nshifts; s++) {
                        // Point i seen from the displaced cell
                        const double xi = x[i] - shifts[3*s];
                        const double yi = y[i] - shifts[3*s+1];
                        const double zi = z[i] - shifts[3*s+2];

                        // Skip the cell when none of its points is in range
                        const double cx = centre[0] - xi;
                        const double cy = centre[1] - yi;
                        const double cz = centre[2] - zi;
                        const double nearest = sqrt(cx*cx + cy*cy + cz*cz) - radius;
                        if (nearest >= rmax) {
                                continue;
                        }
                        const int with_model = (nearest < model_rmax);

                        for (j0 = 0; j0 < npoints; j0 += CHUNK) {
                                nj = npoints - j0;
                                if (nj > CHUNK) {
                                        nj = CHUNK;
                                }

                                for (k = 0; k < nj; k++) {
                                        const double dx = x[j0+k] - xi;
                                        const double dy = y[j0+k] - yi;
                                        const double dz = z[j0+k] - zi;
                                        const double rr = dx*dx + dy*dy + dz*dz;
                                        const double gi = w0i * rr + kappai;
                                        const double gj = w0[j0+k] * rr + kappa[j0+k];
                                        const double gt = gi + gj;
                                        r2[k] = rr;
                                        t[k] = q[j0+k] / (gi * gj * gt);
                                        u[k] = t[k] * (1. / gi + 1. / gt);
                                }
                                for (k = 0; k < nj; k++) {
                                        b = (int)(sqrt(r2[k]) * inv_width);
                                        if (b > nbins) {
                                                b = nbins;
                                        }
                                        bin[k] = b;
                                        fi[b] += t[k];
                                        ui[b] += u[k];
                                        wi[b] += u[k] * r2[k];
                                }
                                if (!with_model) {
                                        continue;
                                }

                                for (m = 0; m < nc2; m++) {
                                        const double c2m = c2[m];
                                        double *am = model_i + 3 * model_nhist * m;
                                        double *bm = am + model_nhist;
                                        double *dm = bm + model_nhist;
                                        for (k = 0; k < nj; k++) {
                                                const double inv = 1. / (r2[k] + c2m);
                                                cube[k] = inv * inv * inv;
                                                fourth[k] = cube[k] * inv;
                                        }
                                        for (k = 0; k < nj; k++) {
                                                b = bin[k];
                                                if (b > model_nbins) {
                                                        b = model_nbins;
                                                }
                                                am[b] += pa[j0+k] * cube[k];
                                                bm[b] += pb[j0+k] * cube[k];
                                                dm[b] += pa[j0+k] * fourth[k];
                                        }
                                }
                        }
                }
        }
        free(pa);
        free(pb);
}
}

/*
 * What the three sums of binned_point_sums over the kernel leave out beyond a
 * radius, with the far lattice replaced by a continuum (to be divided by the
 * cell volume):
 *
 * tails[(3*i + t)*nradii + r] = sum_j int_{R > radii[r]} (summand t) d^3R
 *
 * With u = 1/R, a = kappa/w0 and a_ij = (kappa_i + kappa_j)/(w0_i + w0_j) the
 * three integrals over (0, 1/radius) are
 *     t = 0:  4 pi p_ij u^2 / D
 *     t = 1:  4 pi p_ij u^4 / D * S
 *     t = 2:  4 pi p_ij u^2 / D * S
 * where D = (1 + a_i u^2)(1 + a_j u^2)(1 + a_ij u^2) and
 * S = 1/[w0_i (1 + a_i u^2)] + 1/[(w0_i + w0_j)(1 + a_ij u^2)]. They are
 * evaluated with the quadrature (nodes, node_weights) of the interval (0, 1).
 */
void point_tails(double *tails, double *q, double *w0, double *kappa, int npoints,
                 double *radii, int nradii,
                 double *nodes, double *node_weights, int nnodes)
{
        const double four_pi = 4. * M_PI;

#pragma omp parallel
{
        double *pa = malloc(sizeof(double) * npoints);
        double *aj = malloc(sizeof(double) * npoints);
        double *aij = malloc(sizeof(double) * npoints);
        double *inv_wsum = malloc(sizeof(double) * npoints);
        int i, j, r, t;

#pragma omp for schedule(dynamic, 4)
        for (i = 0; i < npoints; i++) {
                const double w0i = w0[i];
                const double ai = kappa[i] / w0i;
                double *tails_i = tails + 3 * (size_t)nradii * i;

                for (j = 0; j < npoints; j++) {
                        pa[j] = q[j] / (w0i * w0[j] * (w0i + w0[j]));
                        aj[j] = kappa[j] / w0[j];
                        aij[j] = (kappa[i] + kappa[j]) / (w0i + w0[j]);
                        inv_wsum[j] = 1. / (w0i + w0[j]);
                }

                for (r = 0; r < nradii; r++) {
                        const double inv_radius = 1. / radii[r];
                        double sum_f = 0;
                        double sum_u = 0;
                        double sum_w = 0;
                        for (t = 0; t < nnodes; t++) {
                                const double u = nodes[t] * inv_radius;
                                const double u2 = u * u;
                                const double weight = four_pi * node_weights[t] * inv_radius * u2;
                                const double di = 1. / (1. + ai * u2);
                                double part_f = 0;
                                double part_w = 0;
                                for (j = 0; j < npoints; j++) {
                                        const double dij = 1. / (1. + aij[j] * u2);
                                        const double common = pa[j] * di * dij / (1. + aj[j] * u2);
                                        part_f += common;
                                        part_w += common * (di / w0i + dij * inv_wsum[j]);
                                }
                                sum_f += weight * part_f;
                                sum_u += weight * u2 * part_w;
                                sum_w += weight * part_w;
                        }
                        tails_i[r] = sum_f;
                        tails_i[nradii + r] = sum_u;
                        tails_i[2*nradii + r] = sum_w;
                }
        }
        free(pa);
        free(aj);
        free(aij);
        free(inv_wsum);
}
}

/*
 * Sums over the points of one cell (no lattice vectors) that give the damping
 * parameter c^2 of the model and its derivatives. With p_ij as above,
 * s_ij = 1/w0_i + 1/(w0_i + w0_j) and h_ij = a_i + a_j + a_ij:
 *
 * moments[5*i + 0] = sum_j p_ij
 * moments[5*i + 1] = sum_j p_ij h_ij
 * moments[5*i + 2] = sum_j p_ij s_ij
 * moments[5*i + 3] = sum_j p_ij s_ij h_ij
 * moments[5*i + 4] = sum_j p_ij [kappa_i/w0_i^2 + (kappa_i + kappa_j)/(w0_i + w0_j)^2]
 */
void point_moments(double *moments, double *q, double *w0, double *kappa, int npoints)
{
        int i, j;

#pragma omp parallel for private(j) schedule(dynamic, 16)
        for (i = 0; i < npoints; i++) {
                const double w0i = w0[i];
                const double kappai = kappa[i];
                const double ai = kappai / w0i;
                double m0 = 0;
                double m1 = 0;
                double m2 = 0;
                double m3 = 0;
                double m4 = 0;
                for (j = 0; j < npoints; j++) {
                        const double wsum = w0i + w0[j];
                        const double p = q[j] / (w0i * w0[j] * wsum);
                        const double s = 1. / w0i + 1. / wsum;
                        const double aij = (kappai + kappa[j]) / wsum;
                        const double h = ai + kappa[j] / w0[j] + aij;
                        m0 += p;
                        m1 += p * h;
                        m2 += p * s;
                        m3 += p * s * h;
                        m4 += p * (ai / w0i + aij / wsum);
                }
                moments[5*i] = m0;
                moments[5*i+1] = m1;
                moments[5*i+2] = m2;
                moments[5*i+3] = m3;
                moments[5*i+4] = m4;
        }
}
