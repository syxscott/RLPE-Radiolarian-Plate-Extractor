const TAXON_QUALIFIERS = new Set([
    "cf", "aff", "sp", "spp", "sensu", "indet", "gr", "subsp", "var", "group", "f", "?"
]);

function isQualifier(token) {
    return TAXON_QUALIFIERS.has(token.toLowerCase().replace(/\.+$/, ""));
}

export function parseLegacyTaxon(value) {
    const tokens = typeof value === "string" ? value.trim().split(/\s+/).filter(Boolean) : [];
    const genus = tokens[0] || "";
    const species = tokens.slice(1).find((token) => !isQualifier(token)) || "";
    return [genus, species];
}

export function specimenTaxonParts(card) {
    const source = card && typeof card === "object" ? card : {};
    const legacyTaxon = [source.taxon_normalized, source.taxon_verbatim]
        .map((value) => typeof value === "string" ? value.trim() : "")
        .find(Boolean) || "";
    const [legacyGenus, legacySpecies] = parseLegacyTaxon(legacyTaxon);
    const genus = source.genus !== null && source.genus !== undefined ? source.genus : legacyGenus;
    const species = source.species !== null && source.species !== undefined ? source.species : legacySpecies;
    return [
        source.family || "",
        genus || "",
        species || ""
    ];
}
