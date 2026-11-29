CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra -std=c11
LDFLAGS ?=
TARGET := minidb
SRC := minidb.c
PYTHON ?= python3
TEST := test_minidb_e2e.py

.PHONY: all clean test e2e quick-test package

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

test: e2e

stress-test: $(TARGET)
	MINIDB_TEST_RECORDS=100000 MINIDB_BIN=$$(pwd)/$(TARGET) MINIDB_PYMOD_DIR=$$(pwd) $(PYTHON) $(TEST)

e2e: $(TARGET)
	MINIDB_BIN=$$(pwd)/$(TARGET) MINIDB_PYMOD_DIR=$$(pwd) $(PYTHON) $(TEST)

quick-test: $(TARGET)
	MINIDB_TEST_RECORDS=1000 MINIDB_BIN=$$(pwd)/$(TARGET) MINIDB_PYMOD_DIR=$$(pwd) $(PYTHON) $(TEST)

package: clean all
	zip -9 minidb_package.zip minidb.c minidb.py README.md Makefile test_minidb_e2e.py

clean:
	rm -f $(TARGET) *.o *.mdb minidb_package.zip
