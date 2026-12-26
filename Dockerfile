# Two images:
#   docker build -t warpdrf .                          checker + conformance tests
#   docker build -t warpdrf-proofs --target proofs .   Rocq proofs
# Add `--build-arg JOBS=8` to compile 8 files at the same time. Each job needs up to 2 GB of memory.
# The Dockerfile has nothing specific to one processor. We built it on arm64.

FROM ubuntu:24.04 AS llvm
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates wget \
 && wget -qO /etc/apt/trusted.gpg.d/apt.llvm.org.asc https://apt.llvm.org/llvm-snapshot.gpg.key \
 && echo "deb http://apt.llvm.org/noble/ llvm-toolchain-noble-21 main" > /etc/apt/sources.list.d/llvm-21.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build pkg-config python3 \
      clang-21 llvm-21-dev llvm-21-tools libmlir-21-dev mlir-21-tools libclang-21-dev libpolly-21-dev \
      zlib1g-dev libzstd-dev libxml2-dev libedit-dev libffi-dev libncurses-dev \
 && rm -rf /var/lib/apt/lists/*
ENV PATH=/usr/lib/llvm-21/bin:$PATH

# The CUDA translator of the checker.
FROM llvm AS translator
ARG JOBS=1
COPY src/c-to-json /src/c-to-json
RUN cd /src/c-to-json \
 && cmake -DCMAKE_BUILD_TYPE=Release -S . -B build \
 && cmake --build build -j $JOBS \
 && cmake -DCMAKE_INSTALL_PREFIX=/opt/translator -DCMAKE_INSTALL_DO_STRIP=1 -P build/cmake_install.cmake

# The test generator, the interpreter, and the raisers.
FROM llvm AS conformance
ARG JOBS=1
# One link step at a time: two of them can fill a small Docker memory.
ENV ONE_LINK="-DCMAKE_JOB_POOLS=link=1 -DCMAKE_JOB_POOL_LINK=link"
COPY src/simt-step /opt/simt-step
COPY src/simt-step-table3 /opt/simt-step-table3
RUN cd /opt/simt-step \
 && cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang-21 -DCMAKE_CXX_COMPILER=clang++-21 $ONE_LINK \
 && cmake --build build -j $JOBS --target simt-step-fuzz simt-step-runner simt-step-test-raiser
RUN cd /opt/simt-step-table3 \
 && cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang-21 -DCMAKE_CXX_COMPILER=clang++-21 $ONE_LINK \
 && cmake --build build -j $JOBS --target simt-step-fuzz simt-step-test-raiser

FROM ubuntu:24.04 AS opam
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates opam build-essential m4 git pkg-config python3 python3-setuptools libgmp-dev libffi-dev unzip rsync \
 && rm -rf /var/lib/apt/lists/*
ARG JOBS=1
ENV OPAMYES=1 OPAMROOTISOK=1 OPAMJOBS=$JOBS
RUN opam init --bare --disable-sandboxing -n && opam switch create main 5.3.0

# WarpDRF-Faial. opam also builds Z3 4.15.2 here.
FROM opam AS checker
COPY src/faial-subgroup/faial.opam src/faial-subgroup/faial.opam.locked /src/faial/
# `.` is necessary: with `./faial.opam`, opam 2.1 ignores the lock file.
RUN cd /src/faial && opam install --deps-only --locked .
COPY src/faial-subgroup /src/faial
RUN cd /src/faial && opam exec -- dune build --root . drf/bin/main.exe \
 && mkdir -p /opt/faial/bin /opt/faial/lib \
 && cp _build/default/drf/bin/main.exe /opt/faial/bin/faial-drf \
 && find "$(opam var prefix)" -name 'libz3.so*' -exec cp {} /opt/faial/lib/ \; \
 && LD_LIBRARY_PATH=/opt/faial/lib ldd /opt/faial/bin/faial-drf > /tmp/libraries && cat /tmp/libraries \
 && ! grep "not found" /tmp/libraries

# The proofs. `docker run --rm warpdrf-proofs` checks them.
FROM opam AS proofs
RUN opam repository add rocq-released https://rocq-prover.org/opam/released \
 && opam install rocq-core.9.1.1 rocq-stdlib.9.0.0 dune.3.23.1 \
 && git clone -q https://gitlab.com/cogumbreiro/aniceto-coq.git /src/aniceto \
 && git -C /src/aniceto checkout -q 93d736307ae1799f68c10aa6fb3fb61ee08232e3 \
 && opam pin add -n rocq-aniceto /src/aniceto && opam install rocq-aniceto
COPY src/warpdrf-proofs /artifact/src/warpdrf-proofs
COPY scripts/check_proofs.sh /artifact/scripts/
WORKDIR /artifact
CMD ["opam", "exec", "--", "scripts/check_proofs.sh"]

# The image for the evaluation: the tools, the test suites, and the llama.cpp kernels.
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      python3 xz-utils libgmp10 libstdc++6 zlib1g libzstd1 libxml2 libedit2 libffi8 libncurses6 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=llvm /usr/lib/llvm-21/lib/libLLVM.so.21.1 /usr/lib/llvm-21/lib/
COPY --from=translator /opt/translator /opt/translator
COPY --from=checker /opt/faial /opt/faial
COPY --from=conformance /opt/simt-step/tools /opt/simt-step/tools
COPY --from=conformance /opt/simt-step/build/tools /opt/simt-step/build/tools
COPY --from=conformance /opt/simt-step-table3/tools /opt/simt-step-table3/tools
COPY --from=conformance /opt/simt-step-table3/build/tools /opt/simt-step-table3/build/tools
RUN printf '/usr/lib/llvm-21/lib\n/opt/faial/lib\n' > /etc/ld.so.conf.d/warpdrf.conf && ldconfig
ENV PATH=/opt/faial/bin:/opt/translator/bin:$PATH
COPY checker /artifact/checker
COPY conformance /artifact/conformance
COPY scripts /artifact/scripts
WORKDIR /artifact
CMD ["scripts/basic_test.sh"]
