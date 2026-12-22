"""Function extents: a primary .pdata entry plus its chained fragments (MSVC split functions)."""
from gerald.x86.pe import PE


def make_pe():
    p = PE(path="t", base=0x140000000, size=0x3000, entry=0x1000, timestamp=0, sections=[], image=bytes(0x3000),
           functions={0x1000: 0x1004, 0x1100: 0x1180},
           fragments={0x1004: (0x1050, 0x1000), 0x1050: (0x1060, 0x1000), 0x2000: (0x2010, 0x1000)})
    p.index_functions()
    return p


def test_extent_runs_through_contiguous_fragments():
    p = make_pe()
    assert p.extent(0x1000) == (0x1000, 0x1060)     # prologue-only primary + two body fragments
    assert p.extent(0x1100) == (0x1100, 0x1180)     # unsplit function: its own entry


def test_chunks_list_every_range_including_cold_code():
    p = make_pe()
    assert p.chunks[0x1000] == [(0x1000, 0x1004), (0x1004, 0x1050), (0x1050, 0x1060), (0x2000, 0x2010)]
    assert p.chunks[0x1100] == [(0x1100, 0x1180)]


def test_function_of_resolves_fragments_to_their_primary():
    p = make_pe()
    assert p.function_of(0x1002) == 0x1000
    assert p.function_of(0x1055) == 0x1000
    assert p.function_of(0x2008) == 0x1000         # cold fragment
    assert p.function_of(0x1150) == 0x1100
    assert p.function_of(0x1090) is None            # between functions
    assert p.function_of(0x2010) is None            # end is exclusive
