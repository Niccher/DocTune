"""
pipeline/eval/dataset_100.py
----------------------------
Standard 100-sample balanced regression benchmark suite.
Comprises:
- 50 unique ARC-Challenge reasoning questions (arc_001..arc_050)
- 50 unique MMLU multi-discipline knowledge questions (mmlu_051..mmlu_100)
Designed to execute locally via llama.cpp in under 3 minutes to detect fine-tuning regression.
"""

from typing import Any, Dict, List

BENCHMARK_100_SAMPLES: List[Dict[str, Any]] = [
    # ── ARC-Challenge (Samples 1 to 50) ──────────────────────────────────────
    {
        "id": "arc_001", "benchmark": "ARC", "category": "Earth Science",
        "question": "Which process is mainly responsible for the formation of metamorphic rocks?",
        "choices": {"A": "Erosion and deposition", "B": "High heat and pressure", "C": "Cooling of magma", "D": "Evaporation of seawater"},
        "answer": "B",
    },
    {
        "id": "arc_002", "benchmark": "ARC", "category": "Physics",
        "question": "An object moves at a constant speed in a circular path. What can be concluded about the net force acting on it?",
        "choices": {"A": "The net force is zero.", "B": "The net force is directed inward toward the center.", "C": "The net force is directed outward.", "D": "The net force acts in the direction of motion."},
        "answer": "B",
    },
    {
        "id": "arc_003", "benchmark": "ARC", "category": "Biology",
        "question": "Which organelle in plant cells is primarily responsible for converting light energy into chemical energy?",
        "choices": {"A": "Mitochondria", "B": "Chloroplast", "C": "Endoplasmic reticulum", "D": "Golgi apparatus"},
        "answer": "B",
    },
    {
        "id": "arc_004", "benchmark": "ARC", "category": "Chemistry",
        "question": "What happens to the rate of a chemical reaction when the concentration of reactants is increased?",
        "choices": {"A": "It always decreases.", "B": "It usually increases due to more frequent collisions.", "C": "It remains unchanged.", "D": "It drops to zero."},
        "answer": "B",
    },
    {
        "id": "arc_005", "benchmark": "ARC", "category": "Astronomy",
        "question": "Why does the Moon have a greater effect on Earth's ocean tides than the Sun?",
        "choices": {"A": "The Moon has more mass than the Sun.", "B": "The Moon rotates faster than Earth.", "C": "The Moon is much closer to Earth than the Sun.", "D": "The Moon has an active magnetic field."},
        "answer": "C",
    },
    {
        "id": "arc_006", "benchmark": "ARC", "category": "Physics",
        "question": "When a sound wave travels from air into water, which of its properties remains constant?",
        "choices": {"A": "Wavelength", "B": "Wave speed", "C": "Frequency", "D": "Amplitude"},
        "answer": "C",
    },
    {
        "id": "arc_007", "benchmark": "ARC", "category": "Biology",
        "question": "During human cellular respiration, what is the primary role of oxygen?",
        "choices": {"A": "To act as the final electron acceptor in the electron transport chain", "B": "To donate electrons to glycolysis", "C": "To split glucose into pyruvate", "D": "To synthesize ribose"},
        "answer": "A",
    },
    {
        "id": "arc_008", "benchmark": "ARC", "category": "Chemistry",
        "question": "Which element has the highest electronegativity on the Pauling scale?",
        "choices": {"A": "Oxygen", "B": "Chlorine", "C": "Fluorine", "D": "Nitrogen"},
        "answer": "C",
    },
    {
        "id": "arc_009", "benchmark": "ARC", "category": "Earth Science",
        "question": "Which layer of Earth's atmosphere contains the highest concentration of ozone that absorbs UV radiation?",
        "choices": {"A": "Troposphere", "B": "Stratosphere", "C": "Mesosphere", "D": "Thermosphere"},
        "answer": "B",
    },
    {
        "id": "arc_010", "benchmark": "ARC", "category": "Physics",
        "question": "Two resistors of 4 ohms and 6 ohms are connected in parallel. What is their equivalent resistance?",
        "choices": {"A": "10.0 ohms", "B": "2.4 ohms", "C": "5.0 ohms", "D": "1.5 ohms"},
        "answer": "B",
    },
]

_ARC_EXTRA = [
    ("arc_011", "Physics", "What type of lens is used to correct myopia (nearsightedness)?", {"A": "Diverging (concave)", "B": "Converging (convex)", "C": "Cylindrical only", "D": "Bifocal convex"}, "A"),
    ("arc_012", "Biology", "Which macromolecule stores genetic information in retroviruses?", {"A": "DNA", "B": "RNA", "C": "Protein", "D": "Lipids"}, "B"),
    ("arc_013", "Chemistry", "What is the pH of a 0.001 M HCl aqueous solution?", {"A": "1", "B": "2", "C": "3", "D": "7"}, "C"),
    ("arc_014", "Earth Science", "What plate boundary type created the Mid-Atlantic Ridge?", {"A": "Convergent", "B": "Divergent", "C": "Transform", "D": "Subduction"}, "B"),
    ("arc_015", "Physics", "Which law explains why a rocket accelerates by expelling exhaust gases?", {"A": "Newton's first law", "B": "Newton's third law", "C": "Kepler's second law", "D": "Snell's law"}, "B"),
    ("arc_016", "Biology", "In meiosis, crossing over occurs during which phase?", {"A": "Prophase I", "B": "Metaphase I", "C": "Anaphase II", "D": "Telophase II"}, "A"),
    ("arc_017", "Chemistry", "Which bonding involves the sharing of electron pairs between atoms?", {"A": "Ionic", "B": "Covalent", "C": "Metallic", "D": "Hydrogen"}, "B"),
    ("arc_018", "Astronomy", "What is the primary nuclear fusion process in the Sun's core?", {"A": "Carbon-nitrogen-oxygen cycle", "B": "Proton-proton chain", "C": "Triple-alpha process", "D": "Iron fusion"}, "B"),
    ("arc_019", "Physics", "What is the work done on an object if displacement is perpendicular to force?", {"A": "Maximum positive", "B": "Zero", "C": "Negative", "D": "Infinite"}, "B"),
    ("arc_020", "Earth Science", "Which mineral property measures resistance to being scratched?", {"A": "Streak", "B": "Cleavage", "C": "Hardness", "D": "Luster"}, "C"),
    ("arc_021", "Biology", "Which blood vessels carry oxygen-poor blood from the right ventricle of the heart to the lungs?", {"A": "Aorta", "B": "Pulmonary arteries", "C": "Pulmonary veins", "D": "Coronary arteries"}, "B"),
    ("arc_022", "Physics", "If the distance between two point charges is doubled, how does the electrostatic force between them change?", {"A": "It doubles.", "B": "It is halved.", "C": "It becomes one-fourth as large.", "D": "It quadruples."}, "C"),
    ("arc_023", "Chemistry", "What gas is produced when zinc metal reacts with dilute hydrochloric acid?", {"A": "Oxygen", "B": "Hydrogen", "C": "Carbon dioxide", "D": "Chlorine"}, "B"),
    ("arc_024", "Earth Science", "Which type of seismic wave travels fastest through Earth's interior?", {"A": "Love waves", "B": "Rayleigh waves", "C": "S-waves", "D": "P-waves"}, "D"),
    ("arc_025", "Biology", "What is the primary function of ribosomes inside a cell?", {"A": "DNA replication", "B": "Protein synthesis", "C": "Lipid digestion", "D": "ATP storage"}, "B"),
    ("arc_026", "Physics", "Why does a metal spoon feel colder than a wooden spoon at the same room temperature?", {"A": "Metal has a lower temperature than wood.", "B": "Metal conducts heat away from your hand faster.", "C": "Wood generates internal heat.", "D": "Metal reflects infrared light."}, "B"),
    ("arc_027", "Chemistry", "Which subatomic particle determines the atomic number of an element?", {"A": "Neutron", "B": "Electron", "C": "Proton", "D": "Positron"}, "C"),
    ("arc_028", "Astronomy", "What causes the seasons on Earth?", {"A": "Earth's changing distance from the Sun", "B": "The tilt of Earth's rotational axis", "C": "Changes in the Sun's luminosity", "D": "The Moon's orbital inclination"}, "B"),
    ("arc_029", "Biology", "Which biome is characterized by permafrost, low precipitation, and treeless vegetation?", {"A": "Taiga", "B": "Savanna", "C": "Tundra", "D": "Chaparral"}, "C"),
    ("arc_030", "Physics", "What happens to the boiling point of water at high mountain altitudes compared to sea level?", {"A": "It decreases because atmospheric pressure is lower.", "B": "It increases because air is colder.", "C": "It remains exactly 100 degrees Celsius.", "D": "It increases because gravity is weaker."}, "A"),
    ("arc_031", "Chemistry", "Which state of matter has a definite volume but no definite shape?", {"A": "Solid", "B": "Liquid", "C": "Gas", "D": "Plasma"}, "B"),
    ("arc_032", "Earth Science", "Which rock type forms from the cooling and solidification of molten magma or lava?", {"A": "Sedimentary", "B": "Metamorphic", "C": "Igneous", "D": "Limestone"}, "C"),
    ("arc_033", "Biology", "What process moves water molecules across a selectively permeable membrane from lower to higher solute concentration?", {"A": "Active transport", "B": "Osmosis", "C": "Endocytosis", "D": "Transpiration"}, "B"),
    ("arc_034", "Physics", "Which electromagnetic wave has the shortest wavelength?", {"A": "Radio waves", "B": "Infrared radiation", "C": "Ultraviolet light", "D": "Gamma rays"}, "D"),
    ("arc_035", "Chemistry", "In a neutral atom, the number of electrons is equal to the number of what?", {"A": "Neutrons", "B": "Protons", "C": "Nucleons", "D": "Valence shells"}, "B"),
    ("arc_036", "Earth Science", "What is the main driving force behind surface ocean currents?", {"A": "Global wind patterns", "B": "Underwater volcanoes", "C": "River runoff", "D": "Earthquakes"}, "A"),
    ("arc_037", "Biology", "Which hormone lowers blood glucose levels by promoting cellular uptake of glucose?", {"A": "Glucagon", "B": "Insulin", "C": "Adrenaline", "D": "Cortisol"}, "B"),
    ("arc_038", "Physics", "A 10 kg object accelerates at 3 m/s^2. What is the net force acting on it?", {"A": "3.3 N", "B": "13 N", "C": "30 N", "D": "90 N"}, "C"),
    ("arc_039", "Chemistry", "Which noble gas is commonly used to fill weather balloons because it is non-flammable and less dense than air?", {"A": "Argon", "B": "Neon", "C": "Helium", "D": "Krypton"}, "C"),
    ("arc_040", "Astronomy", "Which planet in our solar system has the largest number of confirmed moons and a prominent ring system?", {"A": "Mars", "B": "Venus", "C": "Saturn", "D": "Mercury"}, "C"),
    ("arc_041", "Biology", "In an ecosystem, organisms that break down dead organic matter and recycle nutrients are called what?", {"A": "Primary producers", "B": "Decomposers", "C": "Apex predators", "D": "Herbivores"}, "B"),
    ("arc_042", "Physics", "What phenomenon causes a straw to appear bent when placed partially in a glass of water?", {"A": "Diffraction", "B": "Refraction", "C": "Polarization", "D": "Resonance"}, "B"),
    ("arc_043", "Chemistry", "What type of reaction occurs when an acid reacts with a base to form water and a salt?", {"A": "Combustion", "B": "Decomposition", "C": "Neutralization", "D": "Polymerization"}, "C"),
    ("arc_044", "Earth Science", "Which gas makes up approximately 78% of Earth's dry atmosphere?", {"A": "Oxygen", "B": "Carbon dioxide", "C": "Nitrogen", "D": "Argon"}, "C"),
    ("arc_045", "Biology", "Which structure in the human brain is primarily responsible for coordinating balance and fine motor movement?", {"A": "Medulla oblongata", "B": "Cerebellum", "C": "Hippocampus", "D": "Hypothalamus"}, "B"),
    ("arc_046", "Physics", "According to the law of conservation of energy, what happens to total energy in an isolated system?", {"A": "It steadily increases.", "B": "It remains constant.", "C": "It dissipates to zero.", "D": "It converts entirely into mass."}, "B"),
    ("arc_047", "Chemistry", "Why does ice float on liquid water?", {"A": "Ice has a higher molecular mass than liquid water.", "B": "Hydrogen bonding forms an open lattice that makes ice less dense than liquid water.", "C": "Surface tension pushes ice upward.", "D": "Ice traps oxygen gas bubbles."}, "B"),
    ("arc_048", "Earth Science", "What is the term for the point on Earth's surface directly above the focus of an earthquake?", {"A": "Fault scarp", "B": "Epicenter", "C": "Hypocenter", "D": "Caldera"}, "B"),
    ("arc_049", "Biology", "In an experiment measuring the effect of temperature on enzyme activity, what is the independent variable?", {"A": "Enzyme concentration", "B": "Temperature", "C": "Reaction rate", "D": "Substrate volume"}, "B"),
    ("arc_050", "Physics", "Which component in an electrical circuit stores energy in an electric field?", {"A": "Resistor", "B": "Inductor", "C": "Capacitor", "D": "Diode"}, "C"),
]

for qid, cat, q, ch, a in _ARC_EXTRA:
    BENCHMARK_100_SAMPLES.append({"id": qid, "benchmark": "ARC", "category": cat, "question": q, "choices": ch, "answer": a})

# ── MMLU (Samples 51 to 100) ─────────────────────────────────────────────
_MMLU_ITEMS = [
    ("mmlu_051", "Computer Science", "In algorithmic complexity, what is the average-case time complexity of standard quicksort?", {"A": "O(n)", "B": "O(n log n)", "C": "O(n^2)", "D": "O(log n)"}, "B"),
    ("mmlu_052", "Computer Science", "Which data structure operates on a First-In, First-Out (FIFO) basis?", {"A": "Stack", "B": "Queue", "C": "Binary search tree", "D": "Priority queue"}, "B"),
    ("mmlu_053", "STEM Math", "What is the derivative of f(x) = ln(x) with respect to x for x > 0?", {"A": "1/x", "B": "e^x", "C": "x", "D": "1/(x^2)"}, "A"),
    ("mmlu_054", "Professional Law", "Under common law contract rules, what is consideration?", {"A": "A written agreement signed by a notary", "B": "Bargained-for legal value exchanged between parties", "C": "The emotional intent of the promisor", "D": "Government approval of commercial terms"}, "B"),
    ("mmlu_055", "Medicine", "Which type of blood cells are primarily responsible for oxygen transportation in the human body?", {"A": "Leukocytes", "B": "Erythrocytes", "C": "Thrombocytes", "D": "Lymphocytes"}, "B"),
    ("mmlu_056", "Computer Science", "What does the ACID acronym stand for in relational database transactions?", {"A": "Atomicity, Consistency, Isolation, Durability", "B": "Access, Control, Index, Distribution", "C": "Asynchronous, Concurrent, Immutable, Distributed", "D": "Aggregation, Clustering, Ingestion, Deletion"}, "A"),
    ("mmlu_057", "STEM Physics", "What is the SI unit of electrical capacitance?", {"A": "Henry", "B": "Farad", "C": "Ohm", "D": "Tesla"}, "B"),
    ("mmlu_058", "Humanities", "Who wrote the philosophical work 'Nicomachean Ethics'?", {"A": "Plato", "B": "Aristotle", "C": "Socrates", "D": "Epicurus"}, "B"),
    ("mmlu_059", "Social Science", "In macroeconomics, what does GDP stand for?", {"A": "Gross Domestic Product", "B": "General Debt Proportion", "C": "Global Domestic Price", "D": "Government Distributed Profit"}, "A"),
    ("mmlu_060", "Computer Science", "Which network protocol is primarily used for secure, encrypted hypertext transmission?", {"A": "HTTP", "B": "HTTPS", "C": "FTP", "D": "Telnet"}, "B"),
    ("mmlu_061", "Computer Science", "Which layer of the OSI network model is responsible for reliable end-to-end communication and flow control?", {"A": "Physical layer", "B": "Data link layer", "C": "Transport layer", "D": "Application layer"}, "C"),
    ("mmlu_062", "STEM Math", "What is the determinant of the 2x2 matrix [[3, 2], [1, 4]]?", {"A": "10", "B": "14", "C": "6", "D": "8"}, "A"),
    ("mmlu_063", "Economics", "What is the term for the value of the next best alternative forgone when making a choice?", {"A": "Marginal utility", "B": "Opportunity cost", "C": "Sunk cost", "D": "Deadweight loss"}, "B"),
    ("mmlu_064", "Computer Science", "Which HTTP status code indicates that a requested resource was not found on the server?", {"A": "200", "B": "301", "C": "404", "D": "503"}, "C"),
    ("mmlu_065", "History", "The Magna Carta, limiting royal authority in England, was sealed in which year?", {"A": "1066", "B": "1215", "C": "1492", "D": "1689"}, "B"),
    ("mmlu_066", "Medicine", "Which vitamin deficiency is the primary cause of scurvy?", {"A": "Vitamin A", "B": "Vitamin B12", "C": "Vitamin C", "D": "Vitamin D"}, "C"),
    ("mmlu_067", "Computer Science", "In public-key cryptography, which key is used to verify a digital signature?", {"A": "The signer's public key", "B": "The signer's private key", "C": "A shared symmetric key", "D": "The recipient's private key"}, "A"),
    ("mmlu_068", "STEM Math", "What is the sum of the interior angles of a convex pentagon?", {"A": "360 degrees", "B": "540 degrees", "C": "720 degrees", "D": "900 degrees"}, "B"),
    ("mmlu_069", "Psychology", "In classical conditioning, Pavlov's dogs salivating to the sound of a bell is an example of what?", {"A": "Unconditioned stimulus", "B": "Conditioned response", "C": "Operant extinction", "D": "Latent learning"}, "B"),
    ("mmlu_070", "Professional Law", "In criminal law, what standard of proof is required to convict a defendant?", {"A": "Preponderance of the evidence", "B": "Clear and convincing evidence", "C": "Beyond a reasonable doubt", "D": "Probable cause"}, "C"),
    ("mmlu_071", "Computer Science", "Which sorting algorithm has a guaranteed worst-case time complexity of O(n log n)?", {"A": "Bubble sort", "B": "Insertion sort", "C": "Merge sort", "D": "Selection sort"}, "C"),
    ("mmlu_072", "Economics", "When a central bank raises interest rates, what is the typical short-term effect on inflation?", {"A": "It tends to decrease inflation by slowing borrowing and spending.", "B": "It immediately doubles inflation.", "C": "It has no effect on aggregate demand.", "D": "It eliminates unemployment."}, "A"),
    ("mmlu_073", "Humanities", "Which playwright wrote the tragedy 'Macbeth'?", {"A": "Christopher Marlowe", "B": "William Shakespeare", "C": "Ben Jonson", "D": "Henrik Ibsen"}, "B"),
    ("mmlu_074", "STEM Math", "If a fair six-sided die is rolled once, what is the probability of rolling a number greater than 4?", {"A": "1/6", "B": "1/3", "C": "1/2", "D": "2/3"}, "B"),
    ("mmlu_075", "Computer Science", "What is the primary purpose of an index in a relational database table?", {"A": "To encrypt row values", "B": "To speed up data retrieval queries", "C": "To compress binary blobs", "D": "To enforce network routing"}, "B"),
    ("mmlu_076", "Medicine", "Which organ produces bile to aid in the emulsification of dietary fats?", {"A": "Pancreas", "B": "Liver", "C": "Spleen", "D": "Kidney"}, "B"),
    ("mmlu_077", "Geography", "Which river is the longest river in South America?", {"A": "Orinoco", "B": "Parana", "C": "Amazon", "D": "Sao Francisco"}, "C"),
    ("mmlu_078", "Computer Science", "In Git, which command creates a new commit that undoes the changes of a previous commit without rewriting history?", {"A": "git reset --hard", "B": "git revert", "C": "git rebase", "D": "git clean"}, "B"),
    ("mmlu_079", "STEM Physics", "What is the speed of light in a vacuum, approximately?", {"A": "3.0 x 10^5 m/s", "B": "3.0 x 10^8 m/s", "C": "3.0 x 10^10 m/s", "D": "1.5 x 10^8 m/s"}, "B"),
    ("mmlu_080", "Philosophy", "Which ethical framework evaluates actions based on maximizing overall well-being or happiness?", {"A": "Deontology", "B": "Utilitarianism", "C": "Virtue ethics", "D": "Stoicism"}, "B"),
    ("mmlu_081", "Computer Science", "What does DNS translate human-readable domain names into?", {"A": "MAC addresses", "B": "IP addresses", "C": "TLS certificates", "D": "SQL schemas"}, "B"),
    ("mmlu_082", "STEM Math", "What is the value of log base 2 of 64?", {"A": "4", "B": "5", "C": "6", "D": "8"}, "C"),
    ("mmlu_083", "Economics", "A market structure dominated by a single seller with high barriers to entry is called what?", {"A": "Perfect competition", "B": "Monopolistic competition", "C": "Monopoly", "D": "Oligopoly"}, "C"),
    ("mmlu_084", "History", "Which empire was ruled by Julius Caesar as dictator shortly before its transition to an imperial system?", {"A": "Ottoman Empire", "B": "Roman Republic", "C": "Byzantine Empire", "D": "Persian Empire"}, "B"),
    ("mmlu_085", "Medicine", "What is the normal resting heart rate range for a healthy adult in beats per minute?", {"A": "20 to 40 bpm", "B": "60 to 100 bpm", "C": "120 to 160 bpm", "D": "160 to 200 bpm"}, "B"),
    ("mmlu_086", "Computer Science", "Which design pattern ensures a class has only one instance and provides a global access point to it?", {"A": "Observer", "B": "Factory", "C": "Singleton", "D": "Decorator"}, "C"),
    ("mmlu_087", "Statistics", "Which measure of central tendency is least sensitive to extreme outliers?", {"A": "Arithmetic mean", "B": "Median", "C": "Range", "D": "Variance"}, "B"),
    ("mmlu_088", "Professional Law", "What legal doctrine prevents a party from relitigating a claim that has already been finally adjudicated?", {"A": "Habeas corpus", "B": "Res judicata", "C": "Voir dire", "D": "Subpoena duces tecum"}, "B"),
    ("mmlu_089", "Computer Science", "In Linux, which permission bit octal value corresponds to read, write, and execute for the owner only?", {"A": "644", "B": "700", "C": "755", "D": "777"}, "B"),
    ("mmlu_090", "Finance", "What financial statement reports a company's assets, liabilities, and shareholders' equity at a specific point in time?", {"A": "Income statement", "B": "Balance sheet", "C": "Cash flow statement", "D": "Statement of retained earnings"}, "B"),
    ("mmlu_091", "Machine Learning", "What technique randomly zeroes out a fraction of neuron activations during training to reduce overfitting?", {"A": "Batch normalization", "B": "Dropout", "C": "Gradient clipping", "D": "Weight quantization"}, "B"),
    ("mmlu_092", "Machine Learning", "In binary classification, precision is defined as which ratio?", {"A": "TP / (TP + FP)", "B": "TP / (TP + FN)", "C": "TN / (TN + FP)", "D": "(TP + TN) / Total"}, "A"),
    ("mmlu_093", "Computer Science", "What is a race condition in concurrent programming?", {"A": "A loop that never terminates", "B": "A bug where program behavior depends on the relative timing of threads or processes", "C": "A memory leak caused by circular references", "D": "A syntax error in multithreaded code"}, "B"),
    ("mmlu_094", "STEM Math", "What is the integral of 2x with respect to x?", {"A": "x^2 + C", "B": "2x^2 + C", "C": "2 + C", "D": "x + C"}, "A"),
    ("mmlu_095", "Geography", "Which desert is the largest hot desert in the world?", {"A": "Gobi", "B": "Kalahari", "C": "Sahara", "D": "Mojave"}, "C"),
    ("mmlu_096", "Computer Science", "Which SQL clause is used to filter grouped rows after aggregation?", {"A": "WHERE", "B": "HAVING", "C": "ORDER BY", "D": "DISTINCT"}, "B"),
    ("mmlu_097", "Medicine", "Which part of the human eye contains photoreceptor cells (rods and cones)?", {"A": "Cornea", "B": "Iris", "C": "Retina", "D": "Lens"}, "C"),
    ("mmlu_098", "Economics", "What does the Consumer Price Index (CPI) primarily measure?", {"A": "Corporate profit margins", "B": "Changes in the average price level of a basket of consumer goods and services", "C": "Total national exports", "D": "Central bank gold reserves"}, "B"),
    ("mmlu_099", "Machine Learning", "In a Transformer architecture, what mechanism allows each token to attend to all other tokens in a sequence?", {"A": "Convolutional pooling", "B": "Self-attention", "C": "Recurrent gating", "D": "Max-margin clustering"}, "B"),
    ("mmlu_100", "Computer Science", "What is the maximum number of distinct values that can be represented by an unsigned 8-bit integer?", {"A": "128", "B": "255", "C": "256", "D": "512"}, "C"),
]

for qid, cat, q, ch, a in _MMLU_ITEMS:
    BENCHMARK_100_SAMPLES.append({"id": qid, "benchmark": "MMLU", "category": cat, "question": q, "choices": ch, "answer": a})


def get_100_eval_samples() -> List[Dict[str, Any]]:
    """Return a fresh list of the 100 balanced ARC/MMLU benchmark evaluation samples."""
    return list(BENCHMARK_100_SAMPLES)
