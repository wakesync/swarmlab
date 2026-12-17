// Compile on the worker: cc -std=c11 -O2 -Wall -o /usr/local/libexec/swarmlab-thin-policy thin_device_policy.c
#define _GNU_SOURCE
#include <errno.h>
// Attach for the lifetime of this VM cgroup. Ancestor restrictions still apply.
#include <fcntl.h>
#include <linux/bpf.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/syscall.h>
#include <unistd.h>

#define INS(op, dst, src, off, imm) {op, dst, src, off, imm}
#define LOAD(offset) INS(BPF_LDX|BPF_W|BPF_MEM, BPF_REG_2, BPF_REG_1, offset, 0)
#define NE(value, skip) INS(BPF_JMP|BPF_JNE|BPF_K, BPF_REG_2, 0, skip, value)
#define RESULT(value) INS(BPF_ALU64|BPF_MOV|BPF_K, BPF_REG_0, 0, 0, value)
#define EXIT INS(BPF_JMP|BPF_EXIT, 0, 0, 0, 0)

static int decimal(const char *text, unsigned long limit) {
    if (*text < 48 || *text > 57) return -1;
    char *end;
    errno = 0;
    unsigned long value = strtoul(text, &end, 10);
    if (errno || *end || value > limit) return -1;
    return (int)value;
}

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    int maj = decimal(argv[2], 4095), min_id = decimal(argv[3], 1048575);
    if (maj < 0 || min_id < 0) return 2;
    int cg = open(argv[1], O_DIRECTORY | O_NOFOLLOW | O_RDONLY);
    if (cg < 0) { perror("cgroup"); return 1; }
    struct bpf_insn program[] = {
        LOAD(0), // access_type: access bits above device type
        INS(BPF_ALU|BPF_AND|BPF_K, BPF_REG_2, 0, 0, 0xffff),
        NE(BPF_DEVCG_DEV_BLOCK, 6), // leave character devices to inherited policy
        LOAD(0),
        INS(BPF_JMP|BPF_JSET|BPF_K, BPF_REG_2, 0, 6, BPF_DEVCG_ACC_MKNOD << 16),
        LOAD(4), NE(maj, 4),
        LOAD(8), NE(min_id, 2),
        RESULT(1), EXIT,
        RESULT(0), EXIT,
    };
    union bpf_attr load = {
        .prog_type = BPF_PROG_TYPE_CGROUP_DEVICE,
        .insn_cnt = sizeof(program) / sizeof(program[0]),
        .insns = (unsigned long)program, .license = (unsigned long)"GPL",
    };
    long fd = syscall(SYS_bpf, BPF_PROG_LOAD, &load, sizeof(load));
    if (fd < 0) { perror("load device policy"); return 1; }
    union bpf_attr attach = {.target_fd = (unsigned)cg, .attach_bpf_fd = (unsigned)fd,
        .attach_type = BPF_CGROUP_DEVICE, .attach_flags = BPF_F_ALLOW_MULTI};
    if (syscall(SYS_bpf, BPF_PROG_ATTACH, &attach, sizeof(attach))) {
        perror("attach device policy"); return 1;
    }
    return 0;
}
