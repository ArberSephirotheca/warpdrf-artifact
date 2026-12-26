#!/bin/bash
# Check the Rocq proofs of Section 3.3 and list the axioms that they use.
set -euo pipefail
cd "$(dirname "$0")/../src/warpdrf-proofs"
dune build src
cat > /tmp/Assumptions.v <<'V'
From Faial.Warp Require Import Agree Delayed Spec.
Check sso_agreement.
Print Assumptions sso_agreement.
Check delayed_agreement.
Print Assumptions delayed_agreement.
Check warpdrf_fails_under_spec.
Print Assumptions warpdrf_fails_under_spec.
V
rocq compile -R _build/default/src Faial /tmp/Assumptions.v
echo "PASS: the proofs compile"
