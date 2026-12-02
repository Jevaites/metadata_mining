"""Write experiments/semantic_top_layer.tsv (2026-12-01 navigation review; semantic_slot_graph.md):
    python3 experiments/semantic_top_layer_build.py experiments/semantic_top_layer.tsv
 One entry per category:
(slot, group, group description, category, category description, mode, [(anchor id, label), ...])."""
import csv, sys
G = {}  # group descriptions
def grp(slot, name, desc): G[(slot, name)] = desc
C = []
def cat(slot, group, name, desc, anchors, mode="include"):
    C.append((slot, group, name, desc, mode, anchors))

# ---------------------------------------------------------------- biome (unchanged)
grp("biome", "Aquatic", "Biomes primarily determined by standing or flowing water, seas or oceans.")
grp("biome", "Terrestrial", "Biomes primarily occurring on land.")
grp("biome", "Human settlement", "Biomes determined by dense or village-scale human settlements.")
grp("biome", "Climate or elevation", "Biome classes expressed primarily by climate, latitude, aridity or elevation; these may overlap aquatic or terrestrial realms.")
grp("biome", "Other biome", "A valid ENVO biome not covered by a preceding navigation category.")
cat("biome", "Aquatic", "Aquatic biome", "Marine and freshwater biomes.", [("ENVO_00002030", "aquatic biome")])
cat("biome", "Terrestrial", "Terrestrial biome", "Forests, grasslands, deserts, tundra, croplands and other land biomes.", [("ENVO_00000446", "terrestrial biome")])
cat("biome", "Human settlement", "Settlement biome", "Urban (dense settlement) and village biomes.",
    [("ENVO_01000248", "dense settlement biome"), ("ENVO_01000246", "village biome")])
cat("biome", "Climate or elevation", "Climate-defined biome", "Tropical, temperate, subtropical (incl. mediterranean), polar and subpolar biomes.",
    [("ENVO_01001830", "tropical biome"), ("ENVO_01001831", "temperate biome"), ("ENVO_01001832", "subtropical biome"),
     ("ENVO_01000339", "polar biome"), ("ENVO_01001834", "subpolar biome")])
cat("biome", "Climate or elevation", "Arid and desert biome", "Arid and desert biomes.",
    [("ENVO_01001838", "arid biome"), ("ENVO_01000179", "desert biome")])
cat("biome", "Climate or elevation", "Mountain biome", "Alpine, subalpine and montane biomes.",
    [("ENVO_01001835", "alpine biome"), ("ENVO_01001837", "subalpine biome"), ("ENVO_01001836", "montane biome")])
cat("biome", "Other biome", "Other biome", "Any other biome.", [("ENVO_00000428", "biome")], "fallback")

# ---------------------------------------------------------------- feature
F = "feature"
AN, HA, PL, AQ, CR, TG, BE, AT, OT = ("Animal anatomical site", "Host-associated environment",
    "Plant anatomical or associated site", "Aquatic and hydrographic", "Cryosphere", "Terrestrial and geological",
    "Built and engineered", "Atmosphere", "Other environmental feature")
grp(F, AN, "A part of an animal or human body (UBERON anatomy) from which the sample was taken.")
grp(F, HA, "An environment defined by a host organism or one of its body parts (ENVO), e.g. intestine environment, skin environment.")
grp(F, PL, "A plant part, or the environment immediately determined by a plant (rhizosphere, rhizoplane).")
grp(F, AQ, "A water body, aquatic zone or layer, or water-related geographic feature (any salinity).")
grp(F, CR, "A frozen environment or feature: glaciers, ice masses, snow and sea-ice areas.")
grp(F, TG, "A land area, ecosystem, soil environment, landform or subsurface feature.")
grp(F, BE, "A constructed, managed or manufactured local environment: buildings, settlements, treatment plants, animal housing, bioreactors and other objects.")
grp(F, AT, "An atmospheric environment, layer or zone.")
grp(F, OT, "Microbial mats and biofilms, and valid features not covered by the categories above.")
cat(F, AN, "Digestive tract", "Gut and its parts (stomach, rumen, intestine, colon, caecum), oesophagus, liver and other digestive organs.",
    [("UBERON_0001007", "digestive system")])
cat(F, AN, "Mouth and oral cavity", "Mouth, teeth, gingiva, tongue and oral surfaces.", [("UBERON_0000165", "mouth")])
cat(F, AN, "Respiratory tract", "Nose, throat, pharynx, airways and lungs.",
    [("UBERON_0001004", "respiratory system"), ("UBERON_0000004", "nose"), ("UBERON_0000341", "throat")])
cat(F, AN, "Skin and body surface", "Skin, epidermis, hair, scales and other external body surfaces.", [("UBERON_0002416", "integumental system")])
cat(F, AN, "Urogenital tract and kidney", "Vagina and other reproductive organs, urethra, bladder, kidney and the cloaca.",
    [("UBERON_0004122", "genitourinary system"), ("UBERON_0000990", "reproductive system"), ("UBERON_0001556", "lower urinary tract"),
     ("UBERON_8450002", "excretory system")])
cat(F, AN, "Nervous system and sense organs", "Brain, spinal cord, nerves, eyes, ears and other sense organs.",
    [("UBERON_0001016", "nervous system"), ("UBERON_0000020", "sense organ")])
cat(F, AN, "Heart, blood vessels and immune organs", "Heart, blood vessels, lymph nodes, spleen, bone marrow and other immune or blood-forming organs.",
    [("UBERON_0004535", "cardiovascular system"), ("UBERON_0002405", "immune system"), ("UBERON_0002390", "hematopoietic system")])
cat(F, AN, "Bone, joint and muscle", "Skeleton, bones, joints, tendons and muscles.",
    [("UBERON_0002204", "musculoskeletal system"), ("UBERON_0018254", "skeletal musculature")])
cat(F, AN, "Glands", "Endocrine and other glands.", [("UBERON_0015204", "glandular system")])
cat(F, AN, "Body region, limb or tail", "Head, neck, trunk, thorax, abdomen, tail, limbs, fins, wings and other body regions or appendages.",
    [("UBERON_0011676", "subdivision of organism along main body axis"), ("UBERON_0000026", "appendage")])
cat(F, AN, "Tissue", "A tissue as the sampled site (epithelium, connective, muscle or other tissue).", [("UBERON_0000479", "tissue")])
cat(F, HA, "Body-site environment", "The environment of a body site or organ of an animal, human or fungus (intestine, mouth, skin environment ...).",
    [("ENVO_2100000", "anatomical entity environment")])
cat(F, HA, "Organism-associated environment", "Environments determined by an organism as a whole or by a small animal: animal-, invertebrate-, plant- or fungus-associated environments (ENVO also places human settlements here).",
    [("ENVO_01001000", "environmental system determined by an organism"),
     ("ENVO_01001055", "environment associated with an animal part or small animal")])
cat(F, PL, "Plant anatomy", "Roots, leaves, stems, flowers, seeds and other plant structures.", [("PO_0025131", "plant anatomical entity")])
cat(F, PL, "Plant-associated environment", "Rhizosphere, rhizoplane and other environments associated with a plant or plant part.",
    [("ENVO_01001001", "plant-associated environment"), ("ENVO_00005801", "rhizosphere"), ("ENVO_01001181", "rhizoplane"),
     ("ENVO_01000999", "rhizosphere environment")])
cat(F, AQ, "Ocean and sea", "Oceans, seas and other marine water bodies; marine zones (littoral, sublittoral ...), water-column layers and clines (photic zone, oxygen minimum zone, thermocline, chemocline) and currents.",
    [("ENVO_00001999", "marine water body"), ("ENVO_01001201", "marine environmental zone"), ("ENVO_01000295", "marine layer"),
     ("ENVO_00000147", "ocean current"), ("ENVO_01000065", "marine oxygen minimum zone"), ("ENVO_01001676", "marine cline")])
cat(F, AQ, "Lake, river and other inland water", "Lakes (fresh or saline), reservoirs, ponds, rivers, streams, canals and springs on land (hot, mineral or freshwater springs).",
    [("ENVO_00000020", "lake"), ("ENVO_01001320", "fresh water body"), ("ENVO_00000033", "pond"), ("ENVO_00000029", "watercourse"),
     ("ENVO_00000051", "hot spring"), ("ENVO_00000125", "mineral spring"), ("ENVO_01000598", "freshwater spring")])
cat(F, AQ, "Coast and estuary", "Coasts, shores, beaches, bays and inlets, lagoons, estuaries, littoral and intertidal zones.",
    [("ENVO_01000687", "coast"), ("ENVO_00000304", "shore"), ("ENVO_00000091", "beach"), ("ENVO_00000475", "inlet"),
     ("ENVO_00000038", "lagoon"), ("ENVO_00000045", "estuary"), ("ENVO_01000407", "littoral zone"), ("ENVO_00000316", "intertidal zone")])
cat(F, AQ, "Wetland", "Marshes (incl. salt marshes), swamps, mangrove swamps, bogs, fens and peatlands.",
    [("ENVO_01001209", "wetland ecosystem"), ("ENVO_00000043", "wetland area")])
cat(F, AQ, "Seafloor, reef and vent", "Sea floor and marine beds, reefs (coral, sponge, mussel), hydrothermal vents, cold and oil seeps, ocean basins, continental shelves and seamounts.",
    [("ENVO_01001378", "marine bed"), ("ENVO_01000143", "marine reef"), ("ENVO_00000215", "hydrothermal vent"), ("ENVO_01000262", "seep"),
     ("ENVO_00002063", "oil seep"), ("ENVO_00002450", "ocean basin"), ("ENVO_00000223", "continental shelf"), ("ENVO_00000264", "seamount"),
     ("ENVO_00000104", "undersea feature")])
cat(F, AQ, "Aquatic environment by water type", "Aquatic environments defined by their water: freshwater, brackish, saline, hypersaline or sea-water environment.",
    [("ENVO_01000317", "aquatic environment")])
cat(F, AQ, "Water-column layer or surface", "Layers and surfaces of a water column: surface layer, thermocline, chemocline, deep chlorophyll maximum, lake and estuarine layers.",
    [("ENVO_01000325", "aquatic layer")])
cat(F, AQ, "Other water body or hydrographic feature", "A water body of unspecified type, a submerged bed, or another water-related feature (bars, levees, alluvial fans, algal blooms).",
    [("ENVO_00000063", "water body"), ("ENVO_00000501", "submerged bed"), ("ENVO_00000012", "hydrographic feature")])
cat(F, CR, "Ice and frozen ground", "Glaciers and ice sheets, ice masses and floes, snow masses, areas of sea, pack, drift or perennial ice and snow, cryospheric layers.",
    [("ENVO_00000133", "glacier"), ("ENVO_01000293", "ice mass"), ("ENVO_03000111", "snow mass"),
     ("ENVO_01000746", "area of perennial ice or snow"), ("ENVO_01001520", "area of sea ice"), ("ENVO_01001519", "area of pack ice"),
     ("ENVO_01001521", "area of drift ice"), ("ENVO_01001609", "cryospheric layer"), ("ENVO_03000143", "cryosphere")])
cat(F, TG, "Soil environment", "Soil as an environment: soil layers and horizons, soil surfaces and biocrusts; not the soil material itself.",
    [("ENVO_01001044", "soil environment"), ("ENVO_06105266", "soil layer"), ("ENVO_01000909", "biocrust")])
cat(F, TG, "Forest, grassland and other vegetated land", "Forests and woodlands, grasslands, savannas, shrubland, tundra and other vegetated areas or terrestrial ecosystems; forest floor and canopy.",
    [("ENVO_01001305", "vegetated area"), ("ENVO_01000816", "area of deciduous forest"), ("ENVO_01001790", "terrestrial ecosystem"),
     ("ENVO_01001582", "forest floor"), ("ENVO_01000355", "vegetation layer")])
cat(F, TG, "Agricultural land", "Agricultural fields and cropland, farms and plantations, pastures, feedlots, aquaculture farms, greenhouses and gardens.",
    [("ENVO_00000077", "agricultural ecosystem"), ("ENVO_00000114", "agricultural field"), ("ENVO_01000892", "area of cropland"),
     ("ENVO_01001183", "arable or pasturable land"), ("ENVO_03600087", "greenhouse"), ("ENVO_00000011", "garden")])
cat(F, TG, "Landform", "Mountains, volcanoes (incl. mud volcanoes), valleys, deserts, shores and banks, flood plains, basins, islands, barren land, open fields and other landforms.",
    [("ENVO_01001886", "landform"), ("ENVO_00000098", "island"), ("ENVO_00000247", "volcano"), ("ENVO_01000752", "area of barren land"),
     ("ENVO_01000352", "field")])
cat(F, TG, "Subsurface", "Caves, aquifers, groundwater and underground water bodies, mines, wells and other below-ground environments.",
    [("ENVO_01001046", "planetary subsurface environment"), ("ENVO_01001776", "subsurface zone of an astronomical body"),
     ("ENVO_00002184", "subsurface landform"), ("ENVO_00000067", "cave"), ("ENVO_00012408", "aquifer"),
     ("ENVO_00000061", "underground water body"), ("ENVO_00000076", "mine"), ("ENVO_00000026", "well")])
cat(F, BE, "Building, facility or other construction", "Buildings and rooms (houses, hospitals, factories, laboratories), plants and other facilities, dams, roads and other human constructions.",
    [("ENVO_01001813", "construction")])
cat(F, BE, "Settlement and anthropogenic environment", "Cities, villages and informal settlements; household, healthcare, laboratory and other human-dominated environments.",
    [("ENVO_01000313", "anthropogenic environment")])
cat(F, BE, "Wastewater or waste treatment plant", "Wastewater and sewage treatment plants and their parts, other waste treatment sites.",
    [("ENVO_00002272", "waste treatment plant")])
cat(F, BE, "Animal housing, nest or aquaculture", "Animal houses and sheds, nests and burrows, fish and other aquaculture farms.",
    [("ENVO_00003040", "animal house"), ("ENVO_00005803", "animal habitation"), ("ENVO_03600074", "aquaculture farm"),
     ("ENVO_00000294", "fish farm")])
cat(F, BE, "Bioreactor, culture vessel or tank", "Bioreactors, fermenters, mesocosms, vivaria and other containment units; ballast, water and oil tanks.",
    [("ENVO_01001816", "biomaterial containment unit"), ("ENVO_01000873", "ballast tank"), ("ENVO_03501254", "water tank"),
     ("ENVO_00002183", "oil tank"), ("ENVO_01000938", "hot tub")])
cat(F, BE, "Vehicle, plumbing or filter", "Vehicles (cars, trucks, ships, aircraft), plumbing fixtures and taps, pumps, water and air filters, air conditioning units.",
    [("ENVO_01000604", "vehicle"), ("ENVO_01000989", "plumbing fixture"), ("ENVO_03600052", "water tap"), ("ENVO_03501266", "pump"),
     ("ENVO_03600086", "water filter"), ("ENVO_00003968", "air filter"), ("ENVO_00002874", "air conditioning unit")])
cat(F, BE, "Other manufactured object", "Any other manufactured object: furniture, tools, appliances, containers, packaging, surfaces.",
    [("ENVO_00003074", "manufactured product")], "fallback")
cat(F, AT, "Atmosphere and atmospheric zone", "The atmosphere, its layers (troposphere, boundary layer ...) and atmospheric zones.",
    [("ENVO_01000267", "atmosphere"), ("ENVO_01000543", "atmospheric layer"), ("ENVO_01001299", "atmospheric zone")])
cat(F, OT, "Microbial mat and biofilm", "Microbial mats, biofilms, environments determined by a biofilm on a surface, and organic matter falls (whale falls, wood falls).",
    [("ENVO_01000549", "mass of biological material"), ("ENVO_01001034", "environment determined by a biofilm on an animal surface"),
     ("ENVO_01001032", "environment determined by a biofilm on a plant surface"), ("ENVO_01001035", "environment determined by a biofilm on a fungal surface"),
     ("ENVO_01001051", "environment determined by a biofilm on a non-saline surface"), ("ENVO_01001056", "environment determined by a biofilm on a saline surface")])
cat(F, OT, "Other environmental system", "Any other environmental system or ecosystem (e.g. ecotones, environments defined by temperature, pressure or pH).",
    [("ENVO_01000254", "environmental system")], "fallback")
cat(F, OT, "Other environmental zone", "Any other environmental zone (e.g. developed areas, plate boundaries, accumulation zones).",
    [("ENVO_01000408", "environmental zone")], "fallback")
cat(F, OT, "Other environmental layer", "Any other layer or surface (e.g. fronts, planetary layers, impermeable surfaces).",
    [("ENVO_01000281", "layer")], "fallback")
cat(F, OT, "Other geographic feature", "Any other geographic feature or part of a planet (e.g. geological fractures, volcanoes, parks, landmasses).",
    [("ENVO_01000813", "astronomical body part")], "fallback")
cat(F, OT, "Other anatomical site", "Any other part of an animal body.", [("UBERON_0001062", "anatomical entity")], "fallback")
cat(F, OT, "Other compounded mass", "Any other mass made of several materials.",
    [("ENVO_01001691", "mass of compounded environmental materials")], "fallback")

# ---------------------------------------------------------------- material
M = "material"
EM, HD, PD, FD, OM = ("Environmental material", "Host-derived material", "Plant-derived material", "Food", "Other environmental material")
grp(M, EM, "A non-host environmental material: water and other liquids, soil, sediment, rock, air, ice, organic, waste or particulate material.")
grp(M, HD, "A substance, excretion or tissue from an animal or human host: ENVO's '... material' terms (blood material, saliva material, fecal material, gill tissue material), as Metalog labels them, and UBERON's substances and tissues.")
grp(M, PD, "Plant-derived material: ENVO plant matter, plant litter, root matter and wood, as Metalog labels them, and PO portions of plant substance or tissue.")
grp(M, FD, "Food or fermented-food material that satisfies the MIxS mass/volume-noun rule.")
grp(M, OM, "A valid environmental material not covered by the categories above.")
cat(M, EM, "Water", "Sea, fresh, ground, river, lake, surface, drinking, waste and other natural or contaminated water.",
    [("ENVO_00002006", "liquid water")])
cat(M, EM, "Soil", "Soil of any kind (forest, agricultural, peat, frozen, compost soil; soil types).", [("ENVO_00001998", "soil")])
cat(M, EM, "Sediment and mud", "Sediment of any kind (marine, lake, stream, anaerobic) and mud.",
    [("ENVO_00002007", "sediment"), ("ENVO_01000001", "mud")])
cat(M, EM, "Sand, dust and other particles", "Sand, dust, clay, silt, gravel, soot and ash.",
    [("ENVO_01000017", "sand"), ("ENVO_00002008", "dust"), ("ENVO_00002982", "clay"), ("ENVO_01000016", "silt"),
     ("ENVO_01000018", "gravel"), ("ENVO_03000021", "soot"), ("ENVO_02000090", "ash")])
cat(M, EM, "Rock, mineral and salt", "Rock, minerals, salt, ore and fossil material.",
    [("ENVO_00001995", "rock"), ("ENVO_01000256", "mineral material"), ("ENVO_00002164", "fossil material")])
cat(M, EM, "Air and gas", "Air, other gases and aerosols.",
    [("ENVO_01000797", "gaseous environmental material"), ("ENVO_00010505", "aerosol")])
cat(M, EM, "Ice, snow and frozen ground", "Ice (incl. sea ice), snow, frost, slush and permafrost.",
    [("ENVO_01001125", "ice"), ("ENVO_01000406", "snow"), ("ENVO_01001850", "frost"), ("ENVO_03000076", "slush ice"),
     ("ENVO_00000134", "permafrost")])
cat(M, EM, "Organic and biogenic material", "Detritus and marine snow, plankton, algal, biofilm and microbial-mat material, soil organic matter and other organic material (ENVO's organic material also holds the plant and host materials of the groups below).",
    [("ENVO_01000155", "organic material"), ("ENVO_01000549", "mass of biological material")])
cat(M, EM, "Waste, sludge and manure", "Wastewater and sewage, activated and other sludge, biosolids, manure, compost and other waste.",
    [("ENVO_00002264", "waste material"), ("ENVO_00002044", "sludge"), ("ENVO_03501300", "manure")])
cat(M, EM, "Agricultural material", "Silage, animal litter and other agricultural materials.",
    [("ENVO_0010003", "agricultural environmental material"), ("ENVO_00002191", "animal litter")])
cat(M, EM, "Building material, plastic, metal or paint", "Concrete, cement, plaster, brick, adobe, glass, plastic, metal, paint and mine tailings.",
    [("ENVO_01000458", "concrete"), ("ENVO_01000462", "masonry cement"), ("ENVO_01000476", "plaster"), ("ENVO_01000474", "brick material"),
     ("ENVO_00002870", "adobe"), ("ENVO_01000480", "glass"), ("ENVO_06105101", "plastic"), ("ENVO_01001069", "metallic material"),
     ("ENVO_02000123", "paint"), ("ENVO_00000003", "mine tailing")])
cat(M, EM, "Other liquid", "Oil, fracking liquid, liquefied gas and other non-water liquids.", [("ENVO_01000815", "liquid environmental material")], "fallback")
cat(M, HD, "Body fluid or secretion", "ENVO bodily fluid materials (blood, saliva, breast milk, cerebrospinal fluid, synovial fluid, sebum material ...) and UBERON organism substances (ruminal fluid, dental plaque, sputum, mucus, urine ...).",
    [("ENVO_02000019", "bodily fluid material"), ("UBERON_0000463", "organism substance")])
cat(M, HD, "Feces and excreta", "ENVO fecal and other excreta materials (feces, urine material, sweat material) and meconium.",
    [("ENVO_02000022", "excreta material"), ("ENVO_00002003", "fecal material")])
cat(M, HD, "Tissue or biopsy", "ENVO tissue materials (gill tissue material ...) and UBERON tissues (epithelium, skin epidermis ...).",
    [("ENVO_01001391", "gill tissue material"), ("UBERON_0000479", "tissue")])
cat(M, PD, "Plant matter, litter, roots and wood", "ENVO plant matter: plant litter, root matter, wood and other plant matter.",
    [("ENVO_01001121", "plant matter"), ("ENVO_01000628", "plant litter"), ("ENVO_01000349", "root matter"), ("ENVO_00002040", "wood"),
     ("ENVO_03501259", "litter")])
cat(M, PD, "Plant substance", "Sap, resin, wax, cuticle and other portions of plant substance.", [("PO_0025161", "portion of plant substance")])
cat(M, PD, "Plant tissue", "PO portions of plant tissue (ground, vascular, epidermal tissue ...) used as the surrounding or displaced medium.", [("PO_0009007", "portion of plant tissue")])
cat(M, FD, "Food material requiring review", "Food materials are navigation candidates; only non-countable material terms may be terminal answers.",
    [("FOODON_00002403", "food material")], "mass_noun_review")
cat(M, OM, "Other environmental material", "Any other environmental material (e.g. lava, scum, foam, wax, colloids).",
    [("ENVO_00010483", "environmental material")], "fallback")
cat(M, OM, "Other mass of environmental material", "Any other portion or mass of environmental material.",
    [("ENVO_01001686", "mass of environmental material")], "fallback")

out = sys.argv[1]
with open(out, "w", newline="") as h:
    w = csv.writer(h, delimiter="\t", lineterminator="\n")
    w.writerow(["slot", "group", "group_description", "category", "category_description", "anchor_id", "anchor_label", "mode"])
    for slot, group, name, desc, mode, anchors in C:
        for a, l in anchors:
            w.writerow([slot, group, G[(slot, group)], name, desc, a, l, mode])
print(sum(len(c[5]) for c in C), "rows,", len(C), "categories")
