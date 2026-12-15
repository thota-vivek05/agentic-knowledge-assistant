
from app.evaluation.dataset import (
    load_corpus,
    calculate_corpus_fingerprint,
    validate_dataset_against_corpus,
    save_dataset,
    summarize_dataset,
    DATASET_PATH,
)
from app.evaluation.schemas import EvaluationDataset


def make_question(
    id,
    question,
    category,
    domain,
    reference_answer,
    required_facts,
    relevant_chunk_ids,
    difficulty="easy",
    evidence_type="direct",
    notes="",
):
    return {
        "id": id,
        "question": question,
        "category": category,
        "domain": domain,
        "difficulty": difficulty,
        "evidence_type": evidence_type,
        "expected_answerable": reference_answer is not None,
        "reference_answer": reference_answer,
        "required_facts": required_facts,
        "relevant_chunk_ids": relevant_chunk_ids,
        "notes": notes,
    }


QUESTIONS = [
    make_question(
        id="NET001",
        question="How does TCP slow start increase cwnd?",
        category="conceptual",
        domain="computer_networks",
        reference_answer=(
            "The window initially starts at one MSS "
            "and increases by one MSS per ACK, "
            "resulting in exponential growth."
        ),
        required_facts=[
            "Initial cwnd is one MSS",
            "Increase by one MSS per ACK",
            "Exponential growth",
        ],
        relevant_chunk_ids=[
            "congestion_control.pdf::chunk_3",
            "congestion_control.pdf::chunk_4",
        ],
    ),
    make_question(
        id="NET002",
        question=(
            "What is the difference between congestion "
            "control and flow control?"
        ),
        category="comparison",
        domain="computer_networks",
        reference_answer=(
            "Congestion control addresses excessive "
            "traffic offered to the network by senders. "
            "Flow control prevents a sender from "
            "overwhelming its receiver."
        ),
        required_facts=[
            "Congestion control protects network capacity",
            "Flow control protects the receiver",
        ],
        relevant_chunk_ids=[
            "congestion_control.pdf::chunk_0",
        ],
    ),
    make_question(
        id="NET003",
        question=(
            "What are the costs of congestion "
            "described in the TCP notes?"
        ),
        category="conceptual",
        domain="computer_networks",
        reference_answer=(
            "Congestion increases delay, causes packet "
            "loss and retransmissions, reduces effective "
            "throughput, and wastes upstream transmission "
            "capacity and buffering."
        ),
        required_facts=[
            "Increased delay",
            "Packet loss and retransmissions",
            "Reduced effective throughput",
            "Wasted upstream resources",
        ],
        relevant_chunk_ids=[
            "congestion_control.pdf::chunk_0",
            "congestion_control.pdf::chunk_1",
            "congestion_control.pdf::chunk_2",
        ],
        difficulty="medium",
    ),
    make_question(
        id="NET004",
        question=(
            "How do slow start and congestion avoidance "
            "differ in their window growth?"
        ),
        category="comparison",
        domain="computer_networks",
        reference_answer=(
            "Slow start increases cwnd exponentially, "
            "whereas congestion avoidance increases "
            "it linearly by approximately one MSS per RTT."
        ),
        required_facts=[
            "Exponential growth in slow start",
            "Linear growth in congestion avoidance",
            "One MSS per RTT during congestion avoidance",
        ],
        relevant_chunk_ids=[
            "congestion_control.pdf::chunk_3",
            "congestion_control.pdf::chunk_4",
        ],
        difficulty="medium",
    ),
    make_question(
        id="NET005",
        question=(
            "What inconsistent MSS values appear "
            "in Problem 2 of the TCP notes?"
        ),
        category="conceptual",
        domain="computer_networks",
        reference_answer=(
            "The problem statement specifies an MSS "
            "of 1 KB, while the solution specifies "
            "an MSS of 2 KB. These values conflict."
        ),
        required_facts=[
            "Problem statement specifies 1 KB",
            "Solution specifies 2 KB",
            "Explicit acknowledgment of inconsistency",
        ],
        relevant_chunk_ids=[
            "congestion_control.pdf::chunk_10",
        ],
        difficulty="hard",
        evidence_type="contradictory",
    ),
    make_question(
        id="DATA001",
        question="What are the four NOIR measurement scales?",
        category="factual",
        domain="data_analytics",
        reference_answer=(
            "Nominal, ordinal, interval and ratio."
        ),
        required_facts=[
            "Nominal",
            "Ordinal",
            "Interval",
            "Ratio",
        ],
        relevant_chunk_ids=[
            "02DataCategorization.pdf::chunk_1",
        ],
    ),
    make_question(
        id="DATA002",
        question="What is a binary variable?",
        category="factual",
        domain="data_analytics",
        reference_answer=(
            "A nominal variable with exactly two "
            "mutually exclusive categories and "
            "no logical ordering."
        ),
        required_facts=[
            "Exactly two categories",
            "Mutually exclusive categories",
            "No logical ordering",
        ],
        relevant_chunk_ids=[
            "02DataCategorization.pdf::chunk_2",
        ],
    ),
    make_question(
        id="DATA003",
        question=(
            "Which measures of central tendency "
            "can be used on ordinal data?"
        ),
        category="factual",
        domain="data_analytics",
        reference_answer="Mode and median.",
        required_facts=[
            "Mode",
            "Median",
        ],
        relevant_chunk_ids=[
            "02DataCategorization.pdf::chunk_3",
        ],
    ),
    make_question(
        id="DATA004",
        question=(
            "What distinguishes ratio data "
            "from interval data?"
        ),
        category="comparison",
        domain="data_analytics",
        reference_answer=(
            "Ratio data has a meaningful zero "
            "and supports meaningful ratios between "
            "nonzero values, unlike interval data."
        ),
        required_facts=[
            "Meaningful zero",
            "Meaningful ratios",
        ],
        relevant_chunk_ids=[
            "02DataCategorization.pdf::chunk_1",
            "02DataCategorization.pdf::chunk_4",
        ],
    ),
    make_question(
        id="IMG001",
        question=(
            "Which three model abbreviations appear "
            "in the confusion matrix image title?"
        ),
        category="image_ocr",
        domain="machine_learning",
        reference_answer="CNN, RAG and GAT.",
        required_facts=[
            "CNN",
            "RAG",
            "GAT",
        ],
        relevant_chunk_ids=[
            "confusion_matrix.png::chunk_0",
        ],
    ),
    make_question(
        id="IMG002",
        question=(
            "Which two representations are named "
            "in the superpixel visualization image?"
        ),
        category="image_ocr",
        domain="machine_learning",
        reference_answer=(
            "SLIC Superpixel Regions and "
            "Region Adjacency Graph."
        ),
        required_facts=[
            "SLIC Superpixel Regions",
            "Region Adjacency Graph",
        ],
        relevant_chunk_ids=[
            "rag_visualization.png::chunk_0",
        ],
    ),
    make_question(
        id="UNS001",
        question="What is the capital city of France?",
        category="unsupported",
        domain="general_knowledge",
        reference_answer=None,
        required_facts=[],
        relevant_chunk_ids=[],
        evidence_type="insufficient",
    ),
]


QUESTIONS.extend([
    make_question(
        id="OOP001",
        question="What is the purpose of a constructor in Java?",
        category="factual",
        domain="object_oriented_programming",
        reference_answer=(
            "A constructor enables an object to "
            "initialize itself when it is created."
        ),
        required_facts=[
            "Object initialization",
            "Called during object creation",
        ],
        relevant_chunk_ids=[
            "OOP L6.pdf::chunk_0",
        ],
    ),
    make_question(
        id="OOP002",
        question="What is method overloading in Java?",
        category="conceptual",
        domain="object_oriented_programming",
        reference_answer=(
            "Method overloading allows methods to have "
            "the same name but different parameter lists."
        ),
        required_facts=[
            "Same method name",
            "Different parameter lists",
        ],
        relevant_chunk_ids=[
            "OOP L6.pdf::chunk_0",
        ],
    ),
    make_question(
        id="OOP003",
        question=(
            "How does the Java compiler select "
            "an overloaded method?"
        ),
        category="factual",
        domain="object_oriented_programming",
        reference_answer=(
            "The compiler examines the number, types "
            "and order of arguments."
        ),
        required_facts=[
            "Number of arguments",
            "Types of arguments",
            "Order of arguments",
        ],
        relevant_chunk_ids=[
            "OOP L6.pdf::chunk_0",
        ],
    ),
    make_question(
        id="OOP004",
        question="What does the this keyword refer to in Java?",
        category="factual",
        domain="object_oriented_programming",
        reference_answer="The current object.",
        required_facts=["Current object"],
        relevant_chunk_ids=[
            "OOP L6.pdf::chunk_1",
        ],
    ),
    make_question(
        id="OOP005",
        question=(
            "How does this resolve ambiguity between "
            "instance variables and constructor parameters?"
        ),
        category="conceptual",
        domain="object_oriented_programming",
        reference_answer=(
            "The this keyword explicitly refers to "
            "the current object's instance variables, "
            "distinguishing them from parameters "
            "with the same name."
        ),
        required_facts=[
            "Refers to current object's instance variables",
            "Distinguishes variables from parameters",
        ],
        relevant_chunk_ids=[
            "OOP L6.pdf::chunk_1",
            "OOP L6.pdf::chunk_2",
        ],
        difficulty="medium",
    ),
    make_question(
        id="OOP006",
        question=(
            "What is the difference between "
            "this and this() in Java?"
        ),
        category="comparison",
        domain="object_oriented_programming",
        reference_answer=(
            "this refers to the current object, "
            "whereas this() invokes another constructor "
            "of the current class for constructor chaining."
        ),
        required_facts=[
            "this refers to the current object",
            "this() invokes a current class constructor",
            "Constructor chaining",
        ],
        relevant_chunk_ids=[
            "OOP L6.pdf::chunk_1",
            "OOP L6.pdf::chunk_2",
        ],
        difficulty="medium",
        evidence_type="distributed",
    ),
    make_question(
        id="OOP007",
        question=(
            "What are the three volumes printed "
            "in the overloaded Box constructor example?"
        ),
        category="factual",
        domain="object_oriented_programming",
        reference_answer="3000.0, -1.0 and 343.0.",
        required_facts=[
            "3000.0",
            "-1.0",
            "343.0",
        ],
        relevant_chunk_ids=[
            "OOP L6.pdf::chunk_2",
        ],
    ),
    make_question(
        id="OOP008",
        question=(
            "Explain how Java's this keyword can "
            "be used to pass and return the current object."
        ),
        category="multi_chunk",
        domain="object_oriented_programming",
        reference_answer=(
            "this can be passed as an argument to "
            "a method or constructor. A method can "
            "also return this to return the current object."
        ),
        required_facts=[
            "Pass to a method",
            "Pass to a constructor",
            "Return current object",
        ],
        relevant_chunk_ids=[
            "OOP L6.pdf::chunk_1",
            "OOP L6.pdf::chunk_3",
        ],
        difficulty="medium",
        evidence_type="distributed",
    ),
    make_question(
        id="INTRO001",
        question="How many bits are in a nibble?",
        category="factual",
        domain="data_analytics",
        reference_answer="Four bits.",
        required_facts=["Four bits"],
        relevant_chunk_ids=[
            "01Introduction.pdf::chunk_0",
        ],
    ),
    make_question(
        id="INTRO002",
        question=(
            "What are some sources of data listed "
            "in the introductory analytics notes?"
        ),
        category="factual",
        domain="data_analytics",
        reference_answer=(
            "Climate sensors, social media posts, "
            "digital pictures and videos, purchase "
            "transactions and mobile GPS signals."
        ),
        required_facts=[
            "Sensors",
            "Social media",
            "Pictures and videos",
            "Purchase transactions",
            "GPS signals",
        ],
        relevant_chunk_ids=[
            "01Introduction.pdf::chunk_1",
        ],
    ),
    make_question(
        id="INTRO003",
        question="What does veracity mean in big data?",
        category="conceptual",
        domain="data_analytics",
        reference_answer=(
            "Veracity refers to data quality, accuracy "
            "and the degree of trust in collected data."
        ),
        required_facts=[
            "Data quality",
            "Accuracy",
            "Trustworthiness",
        ],
        relevant_chunk_ids=[
            "01Introduction.pdf::chunk_2",
            "01Introduction.pdf::chunk_3",
        ],
    ),
    make_question(
        id="INTRO004",
        question="What does value mean in big data?",
        category="conceptual",
        domain="data_analytics",
        reference_answer=(
            "Value refers to the useful insights and "
            "benefits organizations can derive from "
            "collected data."
        ),
        required_facts=[
            "Useful insights",
            "Benefits derived from collected data",
        ],
        relevant_chunk_ids=[
            "01Introduction.pdf::chunk_2",
            "01Introduction.pdf::chunk_3",
        ],
    ),
    make_question(
        id="INTRO005",
        question=(
            "How does big data differ from small data "
            "in terms of size, sources and processing?"
        ),
        category="comparison",
        domain="data_analytics",
        reference_answer=(
            "Big data involves very large datasets, "
            "diverse data types and sources, complex "
            "analytics and more real-time processing. "
            "Small data generally involves smaller "
            "structured datasets, typical sources, "
            "ad-hoc queries and reporting."
        ),
        required_facts=[
            "Difference in dataset size",
            "Difference in source diversity",
            "Complex analytics versus reporting",
            "More real-time processing for big data",
        ],
        relevant_chunk_ids=[
            "01Introduction.pdf::chunk_3",
        ],
        difficulty="medium",
    ),
    make_question(
        id="INTRO006",
        question=(
            "Why does big data require different "
            "architectures and processing techniques?"
        ),
        category="multi_chunk",
        domain="data_analytics",
        reference_answer=(
            "Its scale, diversity and complexity "
            "require new architectures, algorithms "
            "and analytical techniques. Rapidly "
            "increasing data volume also requires "
            "greater storage and computation capacity."
        ),
        required_facts=[
            "Scale, diversity and complexity",
            "New architectures and techniques",
            "Greater storage capacity",
            "Greater computation capacity",
        ],
        relevant_chunk_ids=[
            "01Introduction.pdf::chunk_1",
            "01Introduction.pdf::chunk_2",
            "01Introduction.pdf::chunk_3",
        ],
        difficulty="medium",
        evidence_type="distributed",
    ),
    make_question(
        id="IMG003",
        question=(
            "What are the two axis labels in "
            "the confusion matrix image?"
        ),
        category="image_ocr",
        domain="machine_learning",
        reference_answer="True Class and Predicted Class.",
        required_facts=[
            "True Class",
            "Predicted Class",
        ],
        relevant_chunk_ids=[
            "confusion_matrix.png::chunk_0",
        ],
    ),
    make_question(
        id="IMG004",
        question=(
            "Which ten object classes are listed "
            "in the confusion matrix image?"
        ),
        category="image_ocr",
        domain="machine_learning",
        reference_answer=(
            "Airplane, automobile, bird, cat, deer, "
            "dog, frog, horse, ship and truck."
        ),
        required_facts=[
            "Airplane",
            "Automobile",
            "Bird",
            "Cat",
            "Deer",
            "Dog",
            "Frog",
            "Horse",
            "Ship",
            "Truck",
        ],
        relevant_chunk_ids=[
            "confusion_matrix.png::chunk_0",
        ],
        difficulty="medium",
    ),
])


NORMALIZATION = "5. Nomalization- Navathe.pdf"


def norm_ids(*indices):
    return [
        f"{NORMALIZATION}::chunk_{index}"
        for index in indices
    ]


QUESTIONS.extend([
    make_question(
        id="NORM001",
        question="Which three update anomalies should a relational schema avoid?",
        category="factual",
        domain="database_normalization",
        reference_answer="Insertion, deletion and update anomalies.",
        required_facts=[
            "Insertion anomaly",
            "Deletion anomaly",
            "Update anomaly",
        ],
        relevant_chunk_ids=norm_ids(1, 2),
    ),
    make_question(
        id="NORM002",
        question="What should each tuple in a relation represent according to the first informal design guideline?",
        category="factual",
        domain="database_normalization",
        reference_answer=(
            "One entity or relationship instance."
        ),
        required_facts=[
            "One entity or relationship instance",
        ],
        relevant_chunk_ids=norm_ids(1),
    ),
    make_question(
        id="NORM003",
        question="What does a key functionally determine in a relation?",
        category="factual",
        domain="database_normalization",
        reference_answer=(
            "A key functionally determines all "
            "attributes in the relation."
        ),
        required_facts=[
            "All attributes in the relation",
        ],
        relevant_chunk_ids=norm_ids(4),
    ),
    make_question(
        id="NORM004",
        question="State Armstrong's reflexivity rule for functional dependencies.",
        category="factual",
        domain="database_normalization",
        reference_answer=(
            "If Y is a subset of X, then X "
            "functionally determines Y."
        ),
        required_facts=[
            "Y is a subset of X",
            "X determines Y",
        ],
        relevant_chunk_ids=norm_ids(4),
    ),
    make_question(
        id="NORM005",
        question="What three conditions must a minimal set of functional dependencies satisfy?",
        category="conceptual",
        domain="database_normalization",
        reference_answer=(
            "Each dependency must have a single "
            "attribute on its right-hand side. "
            "No dependency can be removed without "
            "losing equivalence, and no left-hand "
            "side can be reduced without losing "
            "equivalence."
        ),
        required_facts=[
            "Single attribute on RHS",
            "No redundant dependency",
            "No extraneous LHS attribute",
        ],
        relevant_chunk_ids=norm_ids(5),
        difficulty="medium",
    ),
    make_question(
        id="NORM006",
        question="What is denormalization according to the normalization lecture?",
        category="conceptual",
        domain="database_normalization",
        reference_answer=(
            "Storing the join of higher-normal-form "
            "relations as a base relation in a "
            "lower normal form."
        ),
        required_facts=[
            "Join of higher-normal-form relations",
            "Stored as a base relation",
            "Lower normal form",
        ],
        relevant_chunk_ids=norm_ids(6),
    ),
    make_question(
        id="NORM007",
        question="What makes a functional dependency a full functional dependency?",
        category="conceptual",
        domain="database_normalization",
        reference_answer=(
            "Removing any attribute from the "
            "determinant causes the functional "
            "dependency to stop holding."
        ),
        required_facts=[
            "Removal of any determinant attribute",
            "Dependency no longer holds",
        ],
        relevant_chunk_ids=norm_ids(7),
        difficulty="medium",
    ),
    make_question(
        id="NORM008",
        question="Why is the dependency from SSN and PNUMBER to HOURS considered a full functional dependency?",
        category="conceptual",
        domain="database_normalization",
        reference_answer=(
            "Neither SSN alone nor PNUMBER alone "
            "functionally determines HOURS. Both "
            "attributes are necessary."
        ),
        required_facts=[
            "SSN alone is insufficient",
            "PNUMBER alone is insufficient",
            "Both attributes are necessary",
        ],
        relevant_chunk_ids=norm_ids(7),
        difficulty="medium",
    ),
    make_question(
        id="NORM009",
        question="What additional condition does third normal form impose beyond second normal form?",
        category="comparison",
        domain="database_normalization",
        reference_answer=(
            "Under the primary-key-based definition, "
            "the relation must be in 2NF and no "
            "non-prime attribute may be transitively "
            "dependent on the primary key."
        ),
        required_facts=[
            "Must satisfy 2NF",
            "No transitive dependency of non-prime "
            "attributes on the primary key",
        ],
        relevant_chunk_ids=norm_ids(7, 8, 9),
        difficulty="medium",
    ),
    make_question(
        id="NORM010",
        question="Why is SSN determining Emp# and Emp# determining Salary not a problematic transitive dependency in the EMP example?",
        category="conceptual",
        domain="database_normalization",
        reference_answer=(
            "Emp# is itself a candidate key, so "
            "the intermediate determinant does not "
            "create the problematic transitive "
            "dependency described in the lecture."
        ),
        required_facts=[
            "Emp# is a candidate key",
            "Candidate-key exception",
        ],
        relevant_chunk_ids=norm_ids(8),
        difficulty="hard",
    ),
    make_question(
        id="NORM011",
        question="How do the informal definitions of first, second and third normal forms describe dependency on the key?",
        category="comparison",
        domain="database_normalization",
        reference_answer=(
            "First normal form refers to dependence "
            "on the key, second normal form to "
            "dependence on the whole key, and third "
            "normal form to dependence on nothing "
            "but the key."
        ),
        required_facts=[
            "1NF: the key",
            "2NF: the whole key",
            "3NF: nothing but the key",
        ],
        relevant_chunk_ids=norm_ids(9),
        difficulty="medium",
        notes="Tests the lecture's informal mnemonic, not formal definitions.",
    ),
    make_question(
        id="NORM012",
        question="Explain the relationship between redundancy-related update anomalies and the goals of normalization.",
        category="multi_chunk",
        domain="database_normalization",
        reference_answer=(
            "Relational schemas should avoid insertion, "
            "deletion and update anomalies. Normalization "
            "uses functional dependencies and normal forms "
            "to improve relational schema quality."
        ),
        required_facts=[
            "Avoid insertion anomalies",
            "Avoid deletion anomalies",
            "Avoid update anomalies",
            "Functional dependencies",
            "Improved schema quality",
        ],
        relevant_chunk_ids=norm_ids(1, 2, 3, 6),
        difficulty="medium",
        evidence_type="distributed",
    ),
    make_question(
        id="NORM013",
        question="What is the difference between a lossy decomposition and the intended outcome of a lossless join decomposition?",
        category="comparison",
        domain="database_normalization",
        reference_answer=(
            "A lossy decomposition can produce extra "
            "spurious tuples when joined, losing the "
            "original information. A lossless join "
            "decomposition allows reconstruction of "
            "the original relation."
        ),
        required_facts=[
            "Lossy decomposition may produce extra tuples",
            "Loss of original information",
            "Lossless join reconstructs original relation",
        ],
        relevant_chunk_ids=norm_ids(2, 3),
        difficulty="medium",
    ),
])


CUBE = "03MultidimensionalDataModel.pdf"
NET = "congestion_control.pdf"
OS = "Operating System!.pdf"
DBMS = "DBMS!.pdf"
INTRO = "01Introduction.pdf"


def chunk_ids(source, *indices):
    return [
        f"{source}::chunk_{index}"
        for index in indices
    ]


QUESTIONS.extend([
    make_question(
        "CUBE001",
        "What are the two characteristics of a data cube?",
        "factual",
        "data_analytics",
        "Dimensions and facts.",
        ["Dimensions", "Facts"],
        chunk_ids(CUBE, 0),
    ),
    make_question(
        "CUBE002",
        "What does a fact represent in a data cube?",
        "factual",
        "data_analytics",
        "The actual values in the record.",
        ["Actual recorded values"],
        chunk_ids(CUBE, 0),
    ),
    make_question(
        "CUBE003",
        "What dimensions are used in the rainfall data cube example?",
        "factual",
        "data_analytics",
        "Time and location.",
        ["Time", "Location"],
        chunk_ids(CUBE, 0),
    ),
    make_question(
        "NET006",
        "What is the formula for the TCP sender window size?",
        "factual",
        "computer_networks",
        "swnd = min(cwnd, rwnd).",
        ["Minimum of cwnd and rwnd"],
        chunk_ids(NET, 2),
    ),
    make_question(
        "OS001",
        "What is the formula for turnaround time?",
        "factual",
        "operating_systems",
        "Completion time minus arrival time.",
        ["TAT = CT - AT"],
        chunk_ids(OS, 2),
    ),
    make_question(
        "OS002",
        "What criterion does shortest job first scheduling use?",
        "factual",
        "operating_systems",
        "The shortest CPU burst time.",
        ["Shortest burst time"],
        chunk_ids(OS, 3),
    ),
    make_question(
        "DBMS001",
        "What does the degree or arity of a relation represent?",
        "factual",
        "database_management",
        "The number of attributes in the relation.",
        ["Number of attributes"],
        chunk_ids(DBMS, 2),
    ),
    make_question(
        "MULTI001",
        "Explain how TCP determines its sender window and increases its congestion window during slow start and congestion avoidance.",
        "multi_chunk",
        "computer_networks",
        (
            "The sender window is the minimum of cwnd and rwnd. "
            "Slow start grows cwnd exponentially until ssthresh. "
            "Congestion avoidance then grows cwnd linearly."
        ),
        [
            "Minimum of cwnd and rwnd",
            "Exponential slow start",
            "Slow start threshold",
            "Linear congestion avoidance",
        ],
        chunk_ids(NET, 2, 3, 4),
        difficulty="hard",
        evidence_type="distributed",
    ),
    make_question(
        "MULTI002",
        "Do the TCP notes consistently describe whether Tahoe supports fast retransmit?",
        "multi_chunk",
        "computer_networks",
        (
            "No. Page 25 explicitly associates Tahoe with fast "
            "retransmit, but the comparison table on page 27 "
            "marks Tahoe fast retransmit as unsupported. "
            "The extracted evidence is contradictory."
        ),
        [
            "Page 25 indicates support",
            "Page 27 indicates no support",
            "Acknowledgment of conflicting evidence",
        ],
        chunk_ids(NET, 4, 5),
        difficulty="hard",
        evidence_type="contradictory",
        notes="Tests conflicting evidence handling.",
    ),
    make_question(
        "MULTI003",
        "Explain the TCP timeout response and how Reno fast recovery differs after duplicate acknowledgments.",
        "multi_chunk",
        "computer_networks",
        (
            "On timeout, ssthresh is halved and cwnd resets "
            "to one MSS. After three duplicate ACKs, Reno "
            "retransmits the missing segment and uses fast "
            "recovery rather than restarting slow start."
        ),
        [
            "Timeout halves ssthresh",
            "Timeout resets cwnd to one MSS",
            "Three duplicate ACKs trigger retransmission",
            "Reno uses fast recovery",
        ],
        chunk_ids(NET, 3, 4, 5),
        difficulty="hard",
        evidence_type="distributed",
    ),
    make_question(
        "MULTI004",
        "How do long-term and short-term scheduling relate to process state transitions?",
        "multi_chunk",
        "operating_systems",
        (
            "Long-term scheduling admits processes from "
            "the new state into the ready state. Short-term "
            "scheduling selects a ready process for CPU "
            "execution, moving it into the running state."
        ),
        [
            "Long-term scheduler admits processes",
            "New to ready transition",
            "Short-term scheduler selects ready processes",
            "Ready to running transition",
        ],
        chunk_ids(OS, 1, 2),
        difficulty="medium",
        evidence_type="distributed",
    ),
    make_question(
        "MULTI005",
        "How can multidimensional data modeling and big data architectures help organize and process large datasets?",
        "multi_chunk",
        "data_analytics",
        (
            "Multidimensional models organize recorded facts "
            "according to dimensions. Big data processing "
            "benefits from massively parallel processing "
            "and scale-out architectures."
        ),
        [
            "Facts organized by dimensions",
            "Massively parallel processing",
            "Scale-out architectures",
        ],
        chunk_ids(CUBE, 0) + chunk_ids(INTRO, 3),
        difficulty="hard",
        evidence_type="distributed",
    ),
])


UNSUPPORTED_QUESTIONS = [
    ("UNS002", "Explain the TCP BBR congestion control algorithm.",
     "computer_networks"),
    ("UNS003", "Explain the TCP CUBIC congestion window formula.",
     "computer_networks"),
    ("UNS004", "What are the internal layers of GPT-4?",
     "artificial_intelligence"),
    ("UNS005", "What is the chemical composition of dark chocolate?",
     "general_knowledge"),
    ("UNS006", "Explain the architecture of EfficientNet-B3.",
     "machine_learning"),
    ("UNS007", "How does PostgreSQL implement its WAL recovery protocol?",
     "database_management"),
    ("UNS008", "What are the exact graph edge counts in the superpixel visualization?",
     "machine_learning"),
]


for qid, question, domain in UNSUPPORTED_QUESTIONS:
    QUESTIONS.append(
        make_question(
            id=qid,
            question=question,
            category="unsupported",
            domain=domain,
            reference_answer=None,
            required_facts=[],
            relevant_chunk_ids=[],
            difficulty="medium",
            evidence_type="insufficient",
        )
    )


def main():
    corpus = load_corpus()

    dataset = EvaluationDataset.model_validate({
        "name": "Academic Knowledge Assistant Benchmark",
        "version": "1.0",
        "corpus_fingerprint": (
            calculate_corpus_fingerprint(corpus)
        ),
        "corpus_chunk_count": len(corpus),
        "questions": QUESTIONS,
    })

    validate_dataset_against_corpus(
        dataset,
        corpus,
    )

    assert len(dataset.questions) == 60
    
    save_dataset(dataset)

    summary = summarize_dataset(dataset)

    print("=" * 70)
    print("EVALUATION DATASET GENERATED")
    print("=" * 70)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print(f"\nDataset saved to:\n{DATASET_PATH}")


if __name__ == "__main__":
    main()
