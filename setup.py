from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class BuildExt(build_ext):
    def build_extensions(self):
        is_msvc = self.compiler.compiler_type == "msvc"
        compile_args = (
            ["/O2", "/DNDEBUG", "/W3"]
            if is_msvc
            else ["-O3", "-DNDEBUG", "-std=c99", "-Wall", "-Wextra"]
        )
        libs = [] if is_msvc else ["m"]
        for ext in self.extensions:
            ext.extra_compile_args = list(ext.extra_compile_args) + compile_args
            ext.libraries = list(ext.libraries) + libs
        super().build_extensions()


ext = Extension(
    "bpath_nx._bpath_ext",
    sources=[
        "src/bpath_nx/_bpath_ext.c",
        "deps/bpath/src/bpath.c",
        "deps/bpath/src/bpath_astar.c",
        "deps/bpath/src/bpath_routing.c",
        "deps/bpath/src/bpath_compact.c",
        "deps/bpath/src/common.c",
        "deps/bpath/src/workspace.c",
    ],
    include_dirs=["deps/bpath/include"],
    depends=[
        "deps/bpath/include/bpath.h",
        "deps/bpath/include/common.h",
        "deps/bpath/src/dmmsy_internal.h",
        "deps/bpath/src/bpath_internal.h",
        "deps/bpath/src/bpath_kernels_inc.h",
        "deps/bpath/src/bpath_astar_inc.h",
        "deps/bpath/src/bpath_routing_inc.h",
    ],
)

setup(ext_modules=[ext], cmdclass={"build_ext": BuildExt})
