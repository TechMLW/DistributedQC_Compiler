OPENQASM 3.0;
include "stdgates.inc";
bit[8] c;
bit[2] aux;
qubit[4] qpu0_data;
qubit[1] qpu0_comm;
qubit[4] qpu1_data;
qubit[1] qpu1_comm;
h qpu1_data[0];
h qpu0_data[0];
h qpu0_data[1];
h qpu1_data[1];
cx qpu1_data[0], qpu1_data[2];
cx qpu0_data[0], qpu0_data[2];
cx qpu0_data[1], qpu0_data[3];
cx qpu1_data[1], qpu1_data[3];
reset qpu1_comm[0];
reset qpu0_comm[0];
h qpu1_comm[0];
cx qpu1_comm[0], qpu0_comm[0];
cx qpu1_data[0], qpu1_comm[0];
aux[0] = measure qpu1_comm[0];
if (aux[0]) {
  x qpu0_comm[0];
}
cx qpu0_comm[0], qpu0_data[2];
h qpu0_comm[0];
aux[1] = measure qpu0_comm[0];
if (aux[1]) {
  z qpu1_data[0];
}
reset qpu1_comm[0];
reset qpu0_comm[0];
cx qpu0_data[0], qpu0_data[3];
reset qpu0_comm[0];
reset qpu1_comm[0];
h qpu0_comm[0];
cx qpu0_comm[0], qpu1_comm[0];
cx qpu0_data[1], qpu0_comm[0];
aux[0] = measure qpu0_comm[0];
if (aux[0]) {
  x qpu1_comm[0];
}
cx qpu1_comm[0], qpu1_data[3];
h qpu1_comm[0];
aux[1] = measure qpu1_comm[0];
if (aux[1]) {
  z qpu0_data[1];
}
reset qpu0_comm[0];
reset qpu1_comm[0];
cx qpu1_data[1], qpu1_data[2];
c[1] = measure qpu0_data[0];
c[3] = measure qpu1_data[1];
c[4] = measure qpu1_data[2];
c[6] = measure qpu0_data[3];
c[0] = measure qpu1_data[0];
c[2] = measure qpu0_data[1];
c[5] = measure qpu0_data[2];
c[7] = measure qpu1_data[3];
