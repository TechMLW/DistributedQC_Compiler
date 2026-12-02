OPENQASM 3.0;
include "stdgates.inc";
bit[4] mid;
bit[8] meas;
qubit[8] q;
rx(2.296224440483754) q[2];
rx(1.5324754011159303) q[3];
ry(0.5613940370213883) q[7];
cx q[4], q[3];
cx q[1], q[6];
cx q[5], q[7];
cx q[0], q[2];
ry(4.461592552787027) q[5];
h q[3];
mid[0] = measure q[3];
if (mid[0]) {
  x q[0];
}
cx q[0], q[7];
cx q[1], q[4];
h q[5];
mid[1] = measure q[5];
if (mid[1]) {
  x q[2];
}
cx q[2], q[6];
ry(3.9804387333308995) q[0];
ry(1.9544178711065021) q[1];
h q[6];
mid[2] = measure q[6];
if (mid[2]) {
  x q[1];
}
cx q[1], q[2];
h q[0];
mid[3] = measure q[0];
if (mid[3]) {
  x q[4];
}
cx q[4], q[5];
cx q[7], q[3];
ry(2.6608848918097134) q[2];
cx q[3], q[2];
cx q[0], q[1];
cx q[4], q[7];
cx q[6], q[5];
rx(5.378519059420902) q[5];
ry(0.9693606828713341) q[7];
cx q[4], q[7];
cx q[3], q[2];
barrier q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7];
meas[0] = measure q[0];
meas[1] = measure q[1];
meas[2] = measure q[2];
meas[3] = measure q[3];
meas[4] = measure q[4];
meas[5] = measure q[5];
meas[6] = measure q[6];
meas[7] = measure q[7];
