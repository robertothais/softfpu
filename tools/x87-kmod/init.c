#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/reboot.h>
#include <unistd.h>
#include <errno.h>
static void load(const char *params) {
  int fd = open("/x87_probe.ko", O_RDONLY);
  if (fd < 0) {
    printf("init: open failed errno=%d\n", errno);
    return;
  }
  long rc = syscall(SYS_finit_module, fd, params, 0);
  int err = errno;
  close(fd);
  printf("init: finit_module(\"%s\") rc=%ld errno=%d\n", params, rc, rc ? err : 0);
  fflush(stdout);
  if (rc == 0) {
    long rm = syscall(SYS_delete_module, "x87_probe", 0);
    printf("init: delete_module rc=%ld\n", rm);
  }
}
int main(void) {
  load("");
  load("arm=0");
  load("arm=1");
  sync();
  reboot(RB_POWER_OFF);
  return 0;
}
