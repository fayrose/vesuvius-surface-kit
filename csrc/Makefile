# Makefile for layer_separator_3d — C++17 O(E) Radix-Bucketed 3D Mutex Watershed
# License: MIT

CXX ?= g++
PORTABLE ?= 0
SRC ?= $(if $(wildcard layer_separator_3d.cpp),layer_separator_3d.cpp,../vesuvius_p2/mutex3d_core.cpp)

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  LIB := liblayer_separator_3d.dylib
  SHARED_FLAG := -dynamiclib
else
  LIB := liblayer_separator_3d.so
  SHARED_FLAG := -shared
endif

ifeq ($(PORTABLE),1)
  ARCH_FLAGS :=
else
  ARCH_FLAGS := -march=native
endif

CXXFLAGS := -O3 -std=c++17 -fPIC $(ARCH_FLAGS) -Wall -Wextra

.PHONY: all test clean

all: $(LIB)

$(LIB): $(SRC)
	$(CXX) $(CXXFLAGS) $(SHARED_FLAG) $< -o $@

test: $(LIB)
	bash build_layer_separator_3d.sh --src "$(SRC)" --out "$(LIB)" --cxx "$(CXX)" $(if $(filter 1,$(PORTABLE)),--portable,) --test

clean:
	rm -f liblayer_separator_3d.so liblayer_separator_3d.dylib
