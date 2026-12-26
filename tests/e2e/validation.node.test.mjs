import test from "node:test";
import assert from "node:assert/strict";
import * as validation from "../../web/js/annotation/validation.js";

const validCard = {
    region_id: "r1",
    family: "Family",
    genus: "Genus",
    species: "species",
    figure_label: "Figure 4",
    specimen_number: "1"
};

test("specimen cards do not require rank or qualifier", () => {
    const card = { ...validCard, taxon_verbatim: "Genus species cf. other" };
    assert.deepEqual(validation.validateSpecimenCard(card), []);
});

test("geo context accepts bilingual stages and coordinate boundaries", () => {
    assert.deepEqual(validation.validateGeoContextValues({
        stage: "卡尼阶Carnian",
        longitude: -180,
        latitude: 90
    }, "g1"), []);
    assert.deepEqual(validation.validateGeoContextValues({
        stage: "诺利阶Norian",
        longitude: 180,
        latitude: -90
    }, "g1"), []);
});

test("geo context rejects unknown stages and invalid coordinates", () => {
    assert.deepEqual(validation.validateGeoContextValues({
        stage: "Jurassic",
        longitude: 181,
        latitude: -91
    }, "g1").map((issue) => [issue.code, issue.aggregate_id, issue.field]), [
        ["invalid_stage", "g1", "stage"],
        ["invalid_longitude", "g1", "longitude"],
        ["invalid_latitude", "g1", "latitude"]
    ]);
    assert.deepEqual(validation.validateGeoContextValues({
        longitude: "-1.5",
        latitude: true
    }, "g1").map((issue) => issue.code), [
        "invalid_longitude",
        "invalid_latitude"
    ]);
});

test("specimen geo snapshots are validated with the specimen id", () => {
    const issues = validation.validateSpecimenCard({
        ...validCard,
        geo_context_snapshot: { stage: "invalid", longitude: 200 }
    }, null, "s1");
    assert.deepEqual(issues.map((issue) => [issue.code, issue.aggregate_id]), [
        ["invalid_stage", "s1"],
        ["invalid_longitude", "s1"]
    ]);
});
