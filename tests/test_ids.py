from nexus20.ids import EntityId, EntityTable


def test_two_entities_with_same_canonical_name_get_distinct_eids():
    t = EntityTable()
    a1 = t.add("Alice", aliases=["A. Smith"], context={"team": "design"})
    a2 = t.add("Alice", aliases=["A. Jones"], context={"team": "school"})
    assert a1 != a2
    assert {c[0] for c in t.resolve("alice")} == {a1, a2}
    # Context boost picks the right one.
    candidates = t.resolve("alice", context={"team": "design"})
    assert candidates[0][0] == a1


def test_alias_lookup_is_normalised():
    t = EntityTable()
    eid = t.add("Apple Inc", aliases=["Apple", "AAPL"])
    assert t.resolve("APPLE")[0][0] == eid
    assert t.resolve("apple inc")[0][0] == eid


def test_round_trip_serialisation(tmp_path):
    t = EntityTable()
    eid = t.add("Cupertino", type="city")
    p = tmp_path / "table.json"
    t.save(p)
    loaded = EntityTable.load(p)
    assert eid in loaded
    assert loaded.label(eid) == "Cupertino"
    assert loaded.type_of(eid) == "city"
