
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Bus:
    bus_i: int
    type: int      # 1 = PQ, 2 = PV, 3 = reference, 4 = isolated
    Pd: float      # real demand [MW]
    Qd: float      # reactive demand [MVAr]
    Gs: float      # shunt conductance [MW at V = 1 p.u.]
    Bs: float      # shunt susceptance [MVAr at V = 1 p.u.]
    area: int
    Vm: float
    Va: float
    baseKV: float
    zone: int
    Vmax: float
    Vmin: float


@dataclass
class Gen:
    bus: int
    Pg: float
    Qg: float
    Qmax: float
    Qmin: float
    Vg: float
    mBase: float
    status: int
    Pmax: float
    Pmin: float
    label: str = ""    # trailing comment in the file, e.g. "NG", "SYNC"


@dataclass
class GenCost:
    model: int         # 1 = piecewise linear, 2 = polynomial
    startup: float
    shutdown: float
    n: int
    params: list       # model 2: [c2, c1, c0] (highest order first)


@dataclass
class Branch:
    fbus: int
    tbus: int
    r: float
    x: float
    b: float
    rateA: float       # [MVA]
    rateB: float
    rateC: float
    ratio: float       # tap ratio, 0 means plain line
    angle: float       # phase shift [deg]
    status: int
    angmin: float      # [deg]
    angmax: float      # [deg]


@dataclass
class Case:
    name: str
    version: str
    baseMVA: float
    bus: list = field(default_factory=list)
    gen: list = field(default_factory=list)
    gencost: list = field(default_factory=list)   # same order as gen
    branch: list = field(default_factory=list)
    areas: list = field(default_factory=list)     # [(area, reference bus), ...]


def read_case(filename):
    filename = str(filename)
    path = Path(filename)
    if not path.is_file():
        try:
            from pandapower.networks import power_system_test_cases
        except ImportError as exc:
            raise ImportError(
                "Loading a pandapower test case requires pandapower to be installed."
            ) from exc

        network_factory = getattr(power_system_test_cases, path.stem, None)
        if not callable(network_factory):
            raise FileNotFoundError(
                f"No case file '{filename}' or pandapower test case "
                f"named '{path.stem}' was found."
            )
        return read_pandapower_case(network_factory())

    tables, scalars, labels = {}, {}, {}
    current = None
    for line in open(path):
        code, _, comment = line.partition("%")
        code = code.strip()
        if current is not None:
            if code.startswith("]"):
                current = None
            elif code:
                tables[current].append([float(v) for v in code.rstrip(";").split()])
                labels.setdefault(current, []).append(comment.strip())
        elif code.startswith("mpc.") and "=" in code:
            key, value = [s.strip() for s in code.rstrip(";").split("=", 1)]
            key = key[4:]
            if value.startswith("["):
                current = key
                tables[key] = []
            else:
                scalars[key] = value.strip("'")

    case = Case(
        name=filename.replace("\\", "/").split("/")[-1].removesuffix(".m"),
        version=scalars.get("version", ""),
        baseMVA=float(scalars["baseMVA"]),
    )
    ints = {"bus_i", "type", "area", "zone", "bus", "status", "model", "n", "fbus", "tbus"}

    def build(cls, row, **extra):
        names = list(cls.__dataclass_fields__)[: len(row)]
        return cls(**{n: int(v) if n in ints else v for n, v in zip(names, row)}, **extra)

    case.bus = [build(Bus, r) for r in tables["bus"]]
    case.gen = [build(Gen, r, label=l) for r, l in zip(tables["gen"], labels["gen"])]
    case.branch = [build(Branch, r) for r in tables["branch"]]
    case.gencost = [GenCost(int(r[0]), r[1], r[2], int(r[3]), r[4:]) for r in tables["gencost"]]
    case.areas = [(int(r[0]), int(r[1])) for r in tables.get("areas", [])]
    return case


def read_pandapower_case(net):
    """Convert a loaded pandapower network to Case; missing costs are zero.

    The current market model supports polynomial costs up to quadratic only.
    """
    import copy

    try:
        from pandapower.converter.pypower.to_ppc import to_ppc
    except ImportError as exc:
        raise ImportError(
            "read_pandapower_case requires pandapower to be installed."
        ) from exc

    ppc = to_ppc(
        copy.deepcopy(net),
        init="flat",
        mode="opf",
        check_connectivity=False,
    )
    case = Case(
        name=getattr(net, "name", None) or "pandapower_network",
        version=str(ppc.get("version", "2")),
        baseMVA=float(ppc["baseMVA"]),
    )
    ints = {"bus_i", "type", "area", "zone", "bus", "status", "fbus", "tbus"}

    def build(cls, row, field_count, **extra):
        names = list(cls.__dataclass_fields__)[:field_count]
        values = {
            name: int(value) if name in ints else float(value)
            for name, value in zip(names, row[:field_count])
        }
        values.update(extra)
        return cls(**values)

    case.bus = [
        build(Bus, row, 13, bus_i=int(row[0]) + 1)
        for row in ppc["bus"]
    ]
    case.gen = [
        build(Gen, row, 10, bus=int(row[0]) + 1)
        for row in ppc["gen"]
    ]
    case.branch = [
        build(
            Branch,
            row,
            13,
            fbus=int(row[0]) + 1,
            tbus=int(row[1]) + 1,
            ratio=0.0 if float(row[8]) == 1.0 else float(row[8]),
        )
        for row in ppc["branch"]
    ]

    n_generators = len(ppc["gen"])
    has_cost_data = bool(
        len(net.get("poly_cost", ())) or len(net.get("pwl_cost", ()))
    )
    gencost = ppc.get("gencost") if has_cost_data else None
    if gencost is None:
        cost_rows = []
    else:
        if getattr(gencost, "ndim", 0) == 1:
            gencost = [gencost]
        if len(gencost) == 2 * n_generators:
            gencost = gencost[:n_generators]
        elif len(gencost) != n_generators:
            raise ValueError(
                "Pandapower returned generator costs that do not match its generators."
            )
        cost_rows = gencost

    case.gencost = []
    for i in range(n_generators):
        if len(cost_rows) == 0:
            case.gencost.append(GenCost(2, 0.0, 0.0, 3, [0.0, 0.0, 0.0]))
            continue

        row = cost_rows[i]
        model, n = int(row[0]), int(row[3])
        if n == 0:
            case.gencost.append(GenCost(2, 0.0, 0.0, 3, [0.0, 0.0, 0.0]))
        elif model != 2 or n > 3:
            raise ValueError(
                f"Generator {i} has a cost format unsupported by this model; "
                "only polynomial costs up to quadratic are supported."
            )
        else:
            params = [float(value) for value in row[4:4 + n]]
            params = [0.0] * (3 - n) + params
            case.gencost.append(
                GenCost(model, float(row[1]), float(row[2]), 3, params)
            )

    return case


if __name__ == "__main__":
    import sys
    c = read_case(sys.argv[1])
    print(c.name, len(c.bus), "buses", len(c.gen), "gens", len(c.branch), "branches")
