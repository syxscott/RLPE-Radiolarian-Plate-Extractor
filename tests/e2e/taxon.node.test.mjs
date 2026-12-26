import test from "node:test";
import assert from "node:assert/strict";
import { parseLegacyTaxon, specimenTaxonParts } from "../../web/js/annotation/taxon.js";

test("legacy taxon parsing skips qualifiers before the species epithet", () => {
    assert.deepEqual(parseLegacyTaxon("Genus cf. species"), ["Genus", "species"]);
    assert.deepEqual(parseLegacyTaxon("Genus aff. species"), ["Genus", "species"]);
    assert.deepEqual(parseLegacyTaxon("Genus species cf. other"), ["Genus", "species"]);
    assert.deepEqual(parseLegacyTaxon("Genus sp."), ["Genus", ""]);
});

test("specimen taxon parts preserve explicitly cleared genus and species fields", () => {
    assert.deepEqual(specimenTaxonParts({
        family: "Family",
        genus: "",
        species: "",
        taxon_normalized: "Legacy cf. name"
    }), ["Family", "", ""]);
    assert.deepEqual(specimenTaxonParts({
        genus: "",
        taxon_normalized: "Legacy species"
    }), ["", "", "species"]);
    assert.deepEqual(specimenTaxonParts({
        species: "",
        taxon_normalized: "Legacy species"
    }), ["", "Legacy", ""]);
});

test("specimen taxon parts fall back to legacy names for null API fields", () => {
    assert.deepEqual(specimenTaxonParts({
        family: null,
        genus: null,
        species: null,
        taxon_normalized: "Genus cf. species"
    }), ["", "Genus", "species"]);
});

test("specimen taxon parts skip blank normalized legacy taxon before verbatim fallback", () => {
    assert.deepEqual(specimenTaxonParts({
        taxon_normalized: " \t\n ",
        taxon_verbatim: "Genus cf. species"
    }), ["", "Genus", "species"]);
    assert.deepEqual(specimenTaxonParts({
        taxon_normalized: "",
        taxon_verbatim: "Verbatim aff. name"
    }), ["", "Verbatim", "name"]);
    assert.deepEqual(specimenTaxonParts({
        taxon_normalized: "   ",
        taxon_verbatim: "\n"
    }), ["", "", ""]);
    assert.deepEqual(specimenTaxonParts({
        genus: "",
        species: "",
        taxon_normalized: "   ",
        taxon_verbatim: "Legacy species"
    }), ["", "", ""]);
});

test("specimen taxon parts prefer explicit family genus species fields", () => {
    assert.deepEqual(specimenTaxonParts({
        family: "Family",
        genus: "Genus",
        species: "species",
        taxon_normalized: "Legacy cf. name"
    }), ["Family", "Genus", "species"]);
    assert.deepEqual(specimenTaxonParts({
        taxon_normalized: "Genus cf. species"
    }), ["", "Genus", "species"]);
});
