"""Rebuild the parallel subgraphs of a tiled state reduction before placement."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Reduction:
    z: int  # independent running states per CTA and head
    t: int  # elements consumed by one update
    splits: int  # independent CTAs per group
    merge_warps: int  # logical stripe instructions, independent of physical placement
    radix: int = 0  # zero means a single final fold
    rescale: bool = False  # first compute one maximum, then scale each contribution

    def __post_init__(self):
        if type(self.rescale) is not bool:
            raise ValueError("Expected a boolean rescale choice")
        if any(type(v) is not int or v < 1 for v in (self.z, self.t, self.splits, self.merge_warps)):
            raise ValueError("A reduction needs positive integer dimensions")
        if self.splits % self.merge_warps or self.merge_warps > 32:
            raise ValueError("Each stripe must cover the same number of partitions")
        if type(self.radix) is not int or (self.radix and not 2 <= self.radix < self.merge_warps):
            raise ValueError("An intermediate fold must shrink the frontier")
        self.levels()

    def levels(self):
        """Sizes of consecutive independent frontiers before the root."""
        widths = [self.merge_warps]
        while self.radix and widths[-1] > self.radix:
            n, rem = divmod(widths[-1], self.radix)
            if rem:
                raise ValueError("Unequal fan-in within a level")
            widths.append(n)
        return tuple(widths)

    def bind(self, region, dim, capacity):
        x = region["x"]
        width = x * self.z // 8
        if (x, dim) not in ((8, 64), (16, 64), (16, 128)) or region["y"] != 4:
            raise ValueError("Unsupported head layout")
        if not 2 <= width <= 32 or not 5 <= self.t <= 32:
            raise ValueError("Unsupported lane group or tile size")
        if self.z * self.t * dim * 4 + 16 > 227 * 1024:
            raise ValueError("Tile exceeds the SM90 shared memory limit")
        if (self.splits - 1) * self.z * self.t >= capacity:
            raise ValueError("The allocation cannot reach the last partition")
        return dict(region, **asdict(self))

    def fold(self, leaves, combine):
        """Construct disjoint operand lists, leaving placement to the scheduler."""
        if len(leaves) != self.merge_warps:
            raise ValueError("Incomplete reduction frontier")
        for width in self.levels()[1:]:
            leaves = [combine(leaves[i * self.radix : (i + 1) * self.radix]) for i in range(width)]
        return combine(leaves)
