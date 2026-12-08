/* Single precision constants of KFOLD, written as C float literals so
 * they round exactly like the FORTRAN REAL constants. Cython would
 * otherwise emit double literals and round them a second time.
 */
#ifndef KFOLD_CONSTS_H
#define KFOLD_CONSTS_H

/* RNAVar: multiloop and terminal penalties (kcal/mol) */
static const float KF_EM = 10.10e0f;
static const float KF_EH = -0.30e0f;
static const float KF_ES = -0.30e0f;
static const float KF_EAU = 0.50e0f;

/* Numeric literals used in the REAL arithmetic of ENERGY/ */
static const float KF_C175 = 1.750e0f;
static const float KF_SIX = 6.0e0f;
static const float KF_THIRTY = 30.0e0f;
static const float KF_THREE = 3.0e0f;
static const float KF_GGG_BONUS = 2.20e0f;
static const float KF_POLYC_TRI = 1.40e0f;
static const float KF_POLYC_A = 1.60e0f;
static const float KF_POLYC_B = 0.30e0f;

#endif
