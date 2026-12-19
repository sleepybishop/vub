HAVE_TREE_SITTER ?= $(shell pkg-config --exists tree-sitter 2>/dev/null && echo 1 || echo 0)
ifeq ($(HAVE_TREE_SITTER),1)
TS_CFLAGS := -DHAVE_TREE_SITTER $(shell pkg-config --cflags tree-sitter)
TS_LDFLAGS := $(shell pkg-config --libs tree-sitter) -ldl
endif

TS_STAMP := .vub-tree-sitter-$(HAVE_TREE_SITTER)

$(TS_STAMP):
	rm -f .vub-tree-sitter-*
	touch $@
