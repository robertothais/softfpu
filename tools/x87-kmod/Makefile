obj-m := x87_probe.o
KDIR ?= /lib/modules/$(shell uname -r)/build

all:
	$(MAKE) LLVM=1 -C $(KDIR) M=$(CURDIR) modules

clean:
	$(MAKE) LLVM=1 -C $(KDIR) M=$(CURDIR) clean
