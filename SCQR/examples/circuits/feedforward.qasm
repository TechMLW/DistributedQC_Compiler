OPENQASM 3.0;
include "stdgates.inc";
qubit[4] q;
bit[2] m;
bit[2] out;
h q[0];
cx q[0], q[1];
m[0] = measure q[0];
if (m[0]) { x q[2]; }
cx q[2], q[3];
m[1] = measure q[3];
if (m[1]) { z q[1]; }
out[0] = measure q[1];
out[1] = measure q[2];
