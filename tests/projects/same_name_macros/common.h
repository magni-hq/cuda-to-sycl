#pragma once
typedef void (*kfn)(float *, int);
kfn pick_a(int m);
kfn pick_b(int m);
void run_a(float *d, int n);
void run_b(float *d, int n);
