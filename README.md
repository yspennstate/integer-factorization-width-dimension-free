# A dimension-free bound for the integer factorization of a positive-definite matrix

Yitzchak Shmalo, Einstein Institute of Mathematics, The Hebrew University of Jerusalem.

Tropp proved that every real positive-definite d x d matrix A with condition number kappa is a positive linear
combination of at most d(d+1)/2 matrices z z^T with integer vectors z whose entries are at most
1 + (1/2) sqrt((d-1) kappa) in absolute value, and believed the dependence on the dimension to be optimal.

The paper shows that no dependence on the dimension is needed: entries of absolute value at most
max{1, ceil((1/2) sqrt(kappa - 1))} suffice in every dimension, and entries in {-1, 0, 1} suffice when kappa <= 5. By an
example of Tropp the constant 1/2 cannot be lowered. The proof writes A - lambda_min(A) I as the second moment of a
random vector in a cube, which a theorem of Ball and Prodromou on sections of the cube makes possible, and rounds that
vector to the integers at random; the rounding error is diagonal and is absorbed by lambda_min(A) I.

- `paper/main.tex`, `paper/main.pdf`: the paper (amsart, 8 pages).
- `code/check_planar_selling_width.py`: for random 2 x 2 positive-definite matrices, computes the least width of an
  integer factorization from an obtuse superbase and checks it against the theorem and against Tropp's example.
- `code/check_planar_worst_orientation.py`: estimates, for m = 1, ..., 4, the largest condition number at which every
  2 x 2 positive-definite matrix has an integer factorization of width m.
- `code/check_sections_lemma.py`: tests the inequality max over the cube of x^T H x >= tr H_+ on 3,000 random
  symmetric matrices in dimensions 2 to 6 (NumPy).
- `code/check_cutoff_lp.py`: tests the case kappa <= 5, entries in {-1, 0, 1}, by linear programming on 95 random
  matrices in dimensions 6 to 8, with two negative controls (NumPy, SciPy).
- `code/*.txt`: the outputs of the four scripts (`python3 -I <script>`; the first two use the standard library only).
