obj-m := x87_probe.o
LLVM ?= 1
KDIR ?= /lib/modules/$(shell uname -r)/build

all:
	$(MAKE) LLVM=$(LLVM) -C $(KDIR) M=$(CURDIR) modules

clean:
	$(MAKE) LLVM=$(LLVM) -C $(KDIR) M=$(CURDIR) clean
