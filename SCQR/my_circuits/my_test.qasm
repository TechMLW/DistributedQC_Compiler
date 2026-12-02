OPENQASM 2.0;
include "qelib1.inc";
qreg q[8];
creg c[8];
h q[0]; h q[1]; h q[2]; h q[3];
cx q[0],q[4]; cx q[1],q[5]; cx q[2],q[6]; cx q[3],q[7];
cx q[0],q[5]; cx q[1],q[6]; cx q[2],q[7]; cx q[3],q[4];
measure q -> c;
