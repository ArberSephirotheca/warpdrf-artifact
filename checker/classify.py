#!/usr/bin/env python3
"""Group the alarms of check.py by cause and print Table 5 of the paper.

  classify.py [--results results.json] [--output generated]

The checker gives one alarm for each solver witness. This script groups the alarms by
source site, joins the groups with the causes in classifications.json (a manual review),
and writes the complete map from alarms to source locations and causes."""

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent
DEFAULT_CLASSIFICATIONS = ROOT / "classifications.json"
DEFAULT_OUTPUT = ROOT / "generated"

EXPECTED_CROSS = {
    ("drf", "drf"): 65,
    ("not_drf", "drf"): 29,
    ("not_drf", "undefined_behavior"): 1,
}
CLASSIFICATIONS = {
    "Confirmed",
    "Input-conditional",
    "Caller-discharged",
    "False positive",
    "Mixed",
    "Unresolved",
}

DIRECT_RE = re.compile(
    r"^obligation#(?P<number>\d+) phase=(?P<phase>\d+) "
    r"array=(?P<object>\S+) left=(?P<left_mode>\S+) "
    r"left_site=(?P<left_site>\S+) right=(?P<right_mode>\S+) "
    r"right_site=(?P<right_site>\S+) (?P<solver>.+?)"
    r"(?: goal=(?P<witness>.*))?$"
)
LOOP_RE = re.compile(
    r"^loop_protocol#(?P<number>\d+) "
    r"source=(?P<protocol>\S+)"
    r"(?: array=(?P<object>\S+) left=(?P<left_mode>\S+) "
    r"left_site=(?P<left_site>\S+) right=(?P<right_mode>\S+) "
    r"right_site=(?P<right_site>\S+))? (?P<solver>.+)$"
)
PARTICIPATION_RE = re.compile(
    r"^site#(?P<number>\d+)\[(?P<operation>[^]]+)\]@(?P<site>\S+) "
    r"(?P<kind>\S+) control_depth=(?P<control_depth>\d+) "
    r"outcome=(?P<outcome>drf|ub\(reason=(?P<reason>[^)]+)\)) "
    r"proof=(?P<proof>\S+)$"
)
SITE_RE = re.compile(r"^(?:(?P<label>.+)@)?(?P<path>.+):(?P<line>\d+):(?P<column>\d+)$")


class InventoryError(RuntimeError):
    pass


@dataclass(frozen=True)
class ParsedSite:
    raw: str
    path: str
    line: int | None
    column: int | None
    label: str


def parse_site(raw: str | None) -> ParsedSite:
    if not raw or raw == "unknown":
        return ParsedSite(raw=raw or "", path="", line=None, column=None, label="")
    match = SITE_RE.match(raw)
    if not match:
        return ParsedSite(raw=raw, path=raw, line=None, column=None, label="")
    path = Path(match.group("path"))
    # The checker prints absolute paths. Keep the part inside llama.cpp.
    parts = path.parts
    path_text = Path(*parts[parts.index("ggml"):]).as_posix() if "ggml" in parts else path.as_posix()
    normalized = f"{path_text}:{match.group('line')}:{match.group('column')}"
    if match.group("label"):
        normalized = f"{match.group('label')}@{normalized}"
    return ParsedSite(
        raw=normalized,
        path=path_text,
        line=int(match.group("line")),
        column=int(match.group("column")),
        label=match.group("label") or "",
    )


def site_key(site: ParsedSite) -> str:
    if site.line is None:
        return site.path
    return f"{site.path}:{site.line}:{site.column}"


def normalized_object(name: str) -> str:
    name = re.sub(r"^@faial_inline_\d+:", "", name)
    return re.sub(r"@AccessState\d+", "@AccessState", name)


def normalized_evidence(line: str) -> str:
    return re.sub(r"/[^\s@]*?/(?=ggml/)", "", line)


def stable_cluster_id(component: str, key: Iterable[str]) -> str:
    parts = [component, *key]
    digest = hashlib.sha1("\0".join(parts).encode()).hexdigest()[:10]
    stem = re.sub(r"[^a-z0-9]+", "-", "-".join(parts[1:4]).lower()).strip("-")
    return f"{component[:4]}-{stem[:42]}-{digest}"


def parse_payload(record: dict[str, Any]) -> dict[str, Any] | None:
    if record.get("timed_out"):
        return None
    try:
        kernels = json.loads(record.get("stdout") or "")["kernels"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    return kernels[0] if len(kernels) == 1 else None


def parse_memory_line(line: str) -> dict[str, Any]:
    match = DIRECT_RE.match(line) or LOOP_RE.match(line)
    if not match:
        raise InventoryError(f"unrecognized memory evidence: {line}")
    item = {key: value or "" for key, value in match.groupdict().items()}
    item["evidence"] = normalized_evidence(line)
    item["kind"] = "obligation" if line.startswith("obligation#") else "loop_protocol"
    item["phase"] = item.get("phase", "")
    item["witness"] = item.get("witness", "")
    item["is_alarm"] = item["solver"].startswith("solver=sat(racy)")
    for side in ("left", "right"):
        parsed = parse_site(item.get(f"{side}_site"))
        item[f"{side}_site"] = asdict(parsed)
    return item


def parse_participation_line(line: str) -> dict[str, Any]:
    match = PARTICIPATION_RE.match(line)
    if not match:
        raise InventoryError(f"unrecognized participation evidence: {line}")
    item = {key: value or "" for key, value in match.groupdict().items()}
    item["evidence"] = normalized_evidence(line)
    item["control_depth"] = int(item["control_depth"])
    item["site"] = asdict(parse_site(item["site"]))
    item["is_alarm"] = bool(item["reason"])
    return item


def memory_cluster_key(instance: dict[str, Any], finding: dict[str, Any]) -> list[str]:
    left = finding["left_site"]
    right = finding["right_site"]
    access_pair = sorted(
        [
            f"{site_key(ParsedSite(**left))}|{finding['left_mode']}",
            f"{site_key(ParsedSite(**right))}|{finding['right_mode']}",
        ]
    )
    return [
        instance["source_file"],
        instance["source_function"],
        normalized_object(finding["object"]),
        *access_pair,
    ]


def participation_cluster_key(
    instance: dict[str, Any], finding: dict[str, Any]
) -> list[str]:
    site = ParsedSite(**finding["site"])
    return [
        instance["source_file"],
        instance["source_function"],
        finding["operation"],
        site_key(site),
        finding["reason"],
    ]


def build_inventory(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    instances: list[dict[str, Any]] = []
    failures: list[str] = []
    for record in records:
        result = parse_payload(record)
        if result is None or "drf_full" not in result:
            continue
        token = result["kernel_name"]
        function, separator, specialization = token.partition("@")
        instance: dict[str, Any] = {
            "instance": record.get("id") or record["file"],
            "source_file": record["file"],
            "kernel_name": token,
            "source_function": function,
            "template_specialization": specialization if separator else "",
            "memory_verdict": result["mem_drf"],
            "participation_verdict": result["subgroup_uniformity"],
            "full_verdict": result["drf_full"],
            "memory_checks": result.get("memory_checks", {}),
            "memory_evidence": [],
            "operation_sites": [],
        }
        try:
            instance["memory_evidence"] = [
                parse_memory_line(line)
                for line in result.get("evidence", [])
                if not line.startswith("unsupported(")
            ]
            instance["operation_sites"] = [
                parse_participation_line(line)
                for line in result.get("subgroup_sites", [])
            ]
        except InventoryError as error:
            failures.append(f"{instance['instance']}: {error}")
            continue

        memory_alarms = [item for item in instance["memory_evidence"] if item["is_alarm"]]
        participation_alarms = [
            item for item in instance["operation_sites"] if item["is_alarm"]
        ]
        if instance["memory_verdict"] == "not_drf" and not memory_alarms:
            failures.append(f"{instance['instance']}: not_drf without a SAT witness")
        if instance["memory_verdict"] == "drf" and memory_alarms:
            failures.append(f"{instance['instance']}: drf with a SAT witness")
        if instance["participation_verdict"] == "undefined_behavior" and not participation_alarms:
            failures.append(f"{instance['instance']}: participation alarm without a UB site")
        if instance["participation_verdict"] == "drf" and participation_alarms:
            failures.append(f"{instance['instance']}: participation pass with a UB site")

        for finding in memory_alarms:
            key = memory_cluster_key(instance, finding)
            finding["cluster_key"] = key
            finding["cluster_id"] = stable_cluster_id("memory", key)
        for finding in participation_alarms:
            key = participation_cluster_key(instance, finding)
            finding["cluster_key"] = key
            finding["cluster_id"] = stable_cluster_id("participation", key)
        instances.append(instance)

    if failures:
        raise InventoryError("inventory validation failed:\n  " + "\n  ".join(failures))
    return sorted(instances, key=lambda item: item["instance"])


def alarm_findings(instances: list[dict[str, Any]]) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for instance in instances:
        for component, field in (
            ("Memory", "memory_evidence"),
            ("Participation", "operation_sites"),
        ):
            for finding in instance[field]:
                if not finding["is_alarm"]:
                    continue
                findings.append(
                    {
                        "instance": instance["instance"],
                        "source_file": instance["source_file"],
                        "source_function": instance["source_function"],
                        "template_specialization": instance["template_specialization"],
                        "component": component,
                        **finding,
                    }
                )
    return sorted(
        findings,
        key=lambda item: (item["component"], item["cluster_id"], item["instance"]),
    )


def mechanical_clusters(findings: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for finding in findings:
        grouped[finding["cluster_id"]].append(finding)
    clusters: dict[str, dict[str, Any]] = {}
    for cluster_id, members in sorted(grouped.items()):
        first = members[0]
        phases = sorted({member.get("phase", "") for member in members})
        if first["component"] == "Memory" and len(phases) > 1:
            raise InventoryError(
                f"memory cluster {cluster_id} spans barrier phases: {phases}"
            )
        clusters[cluster_id] = {
            "cluster_id": cluster_id,
            "cluster_key": first["cluster_key"],
            "component": first["component"],
            "source_file": first["source_file"],
            "source_function": first["source_function"],
            "instances": sorted({member["instance"] for member in members}),
            "solver_findings": len(members),
            "objects": sorted(
                {member.get("object", "") for member in members if member.get("object")}
            ),
            "access_modes": sorted(
                {
                    f"{member.get('left_mode', '')} -> {member.get('right_mode', '')}"
                    for member in members
                    if member.get("left_mode") or member.get("right_mode")
                }
            ),
            "barrier_phases": phases,
            "failure_reasons": sorted(
                {member.get("reason", "") for member in members if member.get("reason")}
            ),
        }
    return clusters


def load_classifications(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError as error:
        raise InventoryError(
            f"classification file not found: {path}"
        ) from error
    except json.JSONDecodeError as error:
        raise InventoryError(f"invalid classification JSON: {error}") from error
    if data.get("schema_version") != 1:
        raise InventoryError("classification schema_version must be 1")
    return data


def join_families(
    clusters: dict[str, dict[str, Any]], classifications: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    assigned: dict[str, str] = {}
    families: list[dict[str, Any]] = []
    for family in classifications.get("families", []):
        family_id = family["id"]
        classification = family["classification"]
        if classification not in CLASSIFICATIONS:
            raise InventoryError(f"{family_id}: invalid classification {classification!r}")
        cluster_ids = family.get("cluster_ids", [])
        if not cluster_ids:
            raise InventoryError(f"{family_id}: cluster_ids must not be empty")
        selected = []
        for cluster_id in cluster_ids:
            if cluster_id not in clusters:
                raise InventoryError(f"{family_id}: unknown cluster {cluster_id}")
            if cluster_id in assigned:
                raise InventoryError(
                    f"cluster {cluster_id} assigned to both {assigned[cluster_id]} and {family_id}"
                )
            assigned[cluster_id] = family_id
            selected.append(clusters[cluster_id])
        instances = sorted(
            {instance for cluster in selected for instance in cluster["instances"]}
        )
        components = {cluster["component"] for cluster in selected}
        if len(components) != 1 or family["component"] not in components:
            raise InventoryError(f"{family_id}: component does not match selected clusters")
        families.append(
            {
                **family,
                "instances": instances,
                "affected_instances": len(instances),
                "solver_findings": sum(cluster["solver_findings"] for cluster in selected),
            }
        )
    missing = sorted(set(clusters) - set(assigned))
    if missing:
        raise InventoryError("unclassified mechanical clusters:\n  " + "\n  ".join(missing))
    return families, assigned


def validate_counts(instances: list[dict[str, Any]], findings: list[dict[str, Any]]) -> None:
    if len(instances) != 95:
        raise InventoryError(f"expected 95 warp-relevant instances, found {len(instances)}")
    cross = Counter(
        (item["memory_verdict"], item["participation_verdict"]) for item in instances
    )
    if cross != Counter(EXPECTED_CROSS):
        raise InventoryError(f"component cross-product changed: {dict(cross)}")
    memory_instances = {item["instance"] for item in findings if item["component"] == "Memory"}
    participation_instances = {
        item["instance"] for item in findings if item["component"] == "Participation"
    }
    if len(memory_instances) != 30 or len(participation_instances) != 1:
        raise InventoryError(
            "finding incidence changed: "
            f"memory={len(memory_instances)}, participation={len(participation_instances)}"
        )
    if len(memory_instances | participation_instances) != 30:
        raise InventoryError(
            f"expected 30 unique alarmed instances, found {len(memory_instances | participation_instances)}"
        )


def csv_cell(value: Any) -> str:
    if isinstance(value, dict):
        if {"raw", "path", "line", "column", "label"} <= value.keys():
            return site_key(ParsedSite(**value))
        return json.dumps(value, sort_keys=True)
    if isinstance(value, list):
        return "; ".join(csv_cell(item) for item in value)
    return str(value)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: csv_cell(row.get(field, "")) for field in fields})


def latex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(character, character) for character in text)


def write_paper_table(path: Path, families: list[dict[str, Any]]) -> None:
    selected = sorted(
        (family for family in families if family.get("paper")),
        key=lambda family: family["paper_order"],
    )
    lines = [
        "% Generated by checker/classify.py.",
        r"\begin{tabular}{@{}p{0.36\columnwidth}p{0.17\columnwidth}rp{0.24\columnwidth}@{}}",
        r"  \toprule",
        r"  Cause category & Condition & Alarms & Outcome \\",
        r"  \midrule",
    ]
    for family in selected:
        lines.append(
            "  "
            + " & ".join(
                [
                    latex_escape(family["name"]),
                    latex_escape(family["component"]),
                    str(family["solver_findings"]),
                    latex_escape(family["classification"]),
                ]
            )
            + r" \\"
        )
    lines.append(
        r"  \midrule \textbf{Total} & & \textbf{"
        + str(sum(family["solver_findings"] for family in selected))
        + r"} & \\"
    )
    lines.extend([r"  \bottomrule", r"\end{tabular}", ""])
    path.write_text("\n".join(lines))


def write_supplement(path: Path, families: list[dict[str, Any]]) -> None:
    lines = [
        "# WarpDRF-Faial llama.cpp Finding Inventory",
        "",
        "This file is generated from `classifications.json` and the analyzer reports.",
        "Counts in different families are incidence counts: an instance may occur in more than one family.",
        "",
        "| Family | Component | Instances | Solver findings | Classification | Root cause |",
        "| --- | --- | ---: | ---: | --- | --- |",
    ]
    for family in families:
        lines.append(
            f"| {family['name']} | {family['component']} | {family['affected_instances']} | "
            f"{family['solver_findings']} | {family['classification']} | {family['root_cause']} |"
        )
    for family in families:
        lines.extend(
            [
                "",
                f"## {family['name']}",
                "",
                f"- **Component:** {family['component']}",
                f"- **Classification:** {family['classification']}",
                f"- **Root cause:** {family['root_cause']}",
                f"- **Validation:** {family['validation']}",
                f"- **Repair/contract:** {family['repair']}",
                f"- **Governing control:** {family.get('governing_control') or 'Not applicable or unresolved.'}",
                f"- **Representative:** `{family['representative']}`",
                f"- **Mechanical clusters:** {', '.join(f'`{item}`' for item in family['cluster_ids'])}",
                "- **Affected instances:**",
            ]
        )
        lines.extend(f"  - `{instance}`" for instance in family["instances"])
    path.write_text("\n".join(lines) + "\n")


def write_outputs(
    output: Path,
    instances: list[dict[str, Any]],
    findings: list[dict[str, Any]],
    clusters: dict[str, dict[str, Any]],
    families: list[dict[str, Any]],
    assigned: dict[str, str],
    paper_table: Path,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    family_by_id = {family["id"]: family for family in families}
    enriched_findings = []
    for finding in findings:
        family = family_by_id[assigned[finding["cluster_id"]]]
        enriched_findings.append(
            {
                **finding,
                "family_id": family["id"],
                "family": family["name"],
                "classification": family["classification"],
                "governing_control": family.get("governing_control", ""),
            }
        )
    (output / "instances.json").write_text(json.dumps(instances, indent=2) + "\n")
    (output / "clusters.json").write_text(
        json.dumps(list(clusters.values()), indent=2) + "\n"
    )
    (output / "families.json").write_text(json.dumps(families, indent=2) + "\n")
    write_csv(
        output / "instances.csv",
        [
            {
                **item,
                "operation_sites": [site["site"] for site in item["operation_sites"]],
                "access_sites": [
                    side
                    for event in item["memory_evidence"]
                    for side in (event["left_site"], event["right_site"])
                    if side["path"]
                ],
                "solver_findings": sum(
                    event["is_alarm"] for event in item["memory_evidence"]
                ),
            }
            for item in instances
        ],
        [
            "instance",
            "source_file",
            "source_function",
            "template_specialization",
            "memory_verdict",
            "participation_verdict",
            "operation_sites",
            "access_sites",
            "solver_findings",
        ],
    )
    write_csv(
        output / "findings.csv",
        enriched_findings,
        [
            "cluster_id",
            "family_id",
            "family",
            "classification",
            "component",
            "instance",
            "source_function",
            "template_specialization",
            "object",
            "left_mode",
            "left_site",
            "right_mode",
            "right_site",
            "operation",
            "site",
            "reason",
            "control_depth",
            "governing_control",
            "phase",
            "solver",
            "witness",
        ],
    )
    write_csv(
        output / "families.csv",
        families,
        [
            "id",
            "name",
            "component",
            "affected_instances",
            "solver_findings",
            "alarm_condition",
            "root_cause",
            "classification",
            "validation",
            "repair",
            "governing_control",
            "representative",
            "instances",
            "cluster_ids",
        ],
    )
    write_supplement(output / "supplementary.md", families)
    paper_table.parent.mkdir(parents=True, exist_ok=True)
    write_paper_table(paper_table, families)


def print_summary(
    instances: list[dict[str, Any]],
    findings: list[dict[str, Any]],
    clusters: dict[str, dict[str, Any]],
    families: list[dict[str, Any]] | None = None,
) -> None:
    cross = Counter(
        (item["memory_verdict"], item["participation_verdict"]) for item in instances
    )
    memory_instances = {item["instance"] for item in findings if item["component"] == "Memory"}
    participation_instances = {
        item["instance"] for item in findings if item["component"] == "Participation"
    }
    print(f"warp-relevant instances: {len(instances)}")
    for key in EXPECTED_CROSS:
        print(f"  {key[0]}/{key[1]}: {cross[key]}")
    print(
        f"alarm incidence: memory={len(memory_instances)}, "
        f"participation={len(participation_instances)}, "
        f"unique={len(memory_instances | participation_instances)}"
    )
    print(f"solver findings: {len(findings)}")
    print(f"mechanical clusters: {len(clusters)}")
    if families is not None:
        print(f"reviewed families: {len(families)}")
        for classification, count in sorted(
            Counter(family["classification"] for family in families).items()
        ):
            print(f"  {classification}: {count}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results.json")
    parser.add_argument("--classifications", type=Path, default=DEFAULT_CLASSIFICATIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    try:
        if not args.results.exists():
            raise InventoryError(f"{args.results} does not exist; run check.py first")
        instances = build_inventory(json.loads(args.results.read_text()))
        findings = alarm_findings(instances)
        clusters = mechanical_clusters(findings)
        validate_counts(instances, findings)
        classifications = load_classifications(args.classifications)
        families, assigned = join_families(clusters, classifications)
        write_outputs(
            args.output,
            instances,
            findings,
            clusters,
            families,
            assigned,
            args.output / "table5.tex",
        )
        print_summary(instances, findings, clusters, families)
        print(f"wrote generated inventory to {args.output}")
        print("\nTable 5: alarms grouped by cause")
        shown = sorted((f for f in families if f.get("paper")), key=lambda f: f["paper_order"])
        for family in shown:
            print(f"  {family['name']:32} {family['component']:14} {family['solver_findings']:3}  {family['classification']}")
        print(f"  {'Total':47} {sum(f['solver_findings'] for f in shown):3}")
        return 0
    except InventoryError as error:
        print(error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
