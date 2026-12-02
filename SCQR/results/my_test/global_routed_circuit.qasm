OPENQASM 3.0;
include "stdgates.inc";
bit[8] c;
bit[2] aux;
qubit[2] qpu0_data;
qubit[1] qpu0_comm;
qubit[2] qpu1_data;
qubit[1] qpu1_comm;
qubit[2] qpu2_data;
qubit[1] qpu2_comm;
qubit[2] qpu3_data;
qubit[2] qpu3_comm;
h qpu2_data[0];
h qpu0_data[0];
h qpu3_data[0];
h qpu1_data[0];
reset qpu2_comm[0];
reset qpu3_comm[0];
h qpu2_comm[0];
cx qpu2_comm[0], qpu3_comm[0];
reset qpu3_comm[1];
reset qpu1_comm[0];
h qpu3_comm[1];
cx qpu3_comm[1], qpu1_comm[0];
cx qpu3_comm[0], qpu3_comm[1];
h qpu3_comm[0];
aux[0] = measure qpu3_comm[0];
aux[1] = measure qpu3_comm[1];
if (aux[1]) {
  x qpu1_comm[0];
}
if (aux[0]) {
  z qpu1_comm[0];
}
cx qpu2_data[0], qpu2_comm[0];
aux[0] = measure qpu2_comm[0];
if (aux[0]) {
  x qpu1_comm[0];
}
cx qpu1_comm[0], qpu1_data[1];
h qpu1_comm[0];
aux[1] = measure qpu1_comm[0];
if (aux[1]) {
  z qpu2_data[0];
}
reset qpu2_comm[0];
reset qpu1_comm[0];
reset qpu0_comm[0];
reset qpu2_comm[0];
h qpu0_comm[0];
cx qpu0_comm[0], qpu2_comm[0];
cx qpu0_data[0], qpu0_comm[0];
aux[0] = measure qpu0_comm[0];
if (aux[0]) {
  x qpu2_comm[0];
}
cx qpu2_comm[0], qpu2_data[1];
h qpu2_comm[0];
aux[1] = measure qpu2_comm[0];
if (aux[1]) {
  z qpu0_data[0];
}
reset qpu0_comm[0];
reset qpu2_comm[0];
reset qpu3_comm[0];
reset qpu0_comm[0];
h qpu3_comm[0];
cx qpu3_comm[0], qpu0_comm[0];
cx qpu3_data[0], qpu3_comm[0];
aux[0] = measure qpu3_comm[0];
if (aux[0]) {
  x qpu0_comm[0];
}
cx qpu0_comm[0], qpu0_data[1];
h qpu0_comm[0];
aux[1] = measure qpu0_comm[0];
if (aux[1]) {
  z qpu3_data[0];
}
reset qpu3_comm[0];
reset qpu0_comm[0];
reset qpu1_comm[0];
reset qpu3_comm[0];
h qpu1_comm[0];
cx qpu1_comm[0], qpu3_comm[0];
cx qpu1_data[0], qpu1_comm[0];
aux[0] = measure qpu1_comm[0];
if (aux[0]) {
  x qpu3_comm[0];
}
cx qpu3_comm[0], qpu3_data[1];
h qpu3_comm[0];
aux[1] = measure qpu3_comm[0];
if (aux[1]) {
  z qpu1_data[0];
}
reset qpu1_comm[0];
reset qpu3_comm[0];
cx qpu2_data[0], qpu2_data[1];
c[0] = measure qpu2_data[0];
c[5] = measure qpu2_data[1];
cx qpu1_data[0], qpu1_data[1];
cx qpu0_data[0], qpu0_data[1];
cx qpu3_data[0], qpu3_data[1];
c[3] = measure qpu1_data[0];
c[4] = measure qpu1_data[1];
c[1] = measure qpu0_data[0];
c[2] = measure qpu3_data[0];
c[6] = measure qpu0_data[1];
c[7] = measure qpu3_data[1];
