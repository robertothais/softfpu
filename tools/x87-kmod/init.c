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
  long rc = syscall(SYS_finit_module, fd, params, 0);
  printf("init: finit_module(\"%s\") rc=%ld errno=%d\n", params, rc, rc ? errno : 0);
  fflush(stdout);
  if (rc == 0) syscall(SYS_delete_module, "x87_probe", 0);
}
int main(void) {
  load("");
  load("arm=0");
  load("arm=1");
  sync();
  reboot(RB_POWER_OFF);
  return 0;
}
