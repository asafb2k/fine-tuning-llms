"""Curated bilingual (English + Hebrew) prompt bank for fine-tuning and evaluation.

Generates 2,100+ distinct, natural prompts across 12 diverse domains (~50% English,
~50% Hebrew) and defines a strictly disjoint 20-prompt held-out evaluation set.
Zero private personal data is included anywhere.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class PromptItem:
    prompt: str
    lang: str  # "en" or "he"
    category: str


# ---------------------------------------------------------------------------
# Held-out evaluation prompts (20 unseen prompts: 10 EN, 10 HE)
# Guaranteed disjoint from training/validation prompts.
# ---------------------------------------------------------------------------
EVAL_PROMPTS: list[PromptItem] = [
    # English (10)
    PromptItem("Explain how hash tables handle collisions and when to prefer chaining over open addressing.", "en", "coding"),
    PromptItem("What is LoRA fine-tuning and why does it work so well with low-rank matrices?", "en", "ml_ai"),
    PromptItem("Why do astronauts float on the International Space Station even though Earth's gravity is still ~90% as strong there?", "en", "science"),
    PromptItem("Explain the Monty Hall problem intuitively so it finally clicks.", "en", "math"),
    PromptItem("How do I make restaurant-style crispy roasted potatoes at home?", "en", "cooking"),
    PromptItem("Plan a memorable 2-day itinerary for a first-time visitor to Kyoto.", "en", "travel"),
    PromptItem("How did the invention of the printing press reshape Europe?", "en", "history"),
    PromptItem("What are three practical habits to avoid context-switching burnout during deep work?", "en", "productivity"),
    PromptItem("Give me a weird, genuinely surprising science fact I can share at dinner.", "en", "trivia"),
    PromptItem("Hey! I have a free rainy Sunday afternoon — what's something fun I should do?", "en", "casual"),
    # Hebrew (10)
    PromptItem("מה ההבדל בין async/await לבין threads בפייתון, ומתי עדיף להשתמש בכל אחד מהם?", "he", "coding"),
    PromptItem("הסבר בצורה ברורה איך עובד מנגנון ה-Attention במודלי Transformer.", "he", "ml_ai"),
    PromptItem("למה הקרח צף על פני המים, ומה היה קורה לחיים בכדור הארץ אם הוא היה שוקע?", "he", "science"),
    PromptItem("מה זה פרדוקס יום ההולדת ולמה מספיקים רק 23 אנשים כדי להגיע לסיכוי של מעל 50%?", "he", "math"),
    PromptItem("איך מכינים שקשוקה עשירה ומאוזנת בלי שהרוטב ייצא חמוץ מדי?", "he", "cooking"),
    PromptItem("תמליץ על מסלול מיוחד ליומיים בליסבון כולל אוכל טוב ותצפיות.", "he", "travel"),
    PromptItem("איך נבנתה תעלת פנמה ולמה היא שינתה את הסחר העולמי?", "he", "history"),
    PromptItem("איך בונים שגרת בוקר פשוטה שבאמת עוזרת להתחיל את היום בפוקוס?", "he", "productivity"),
    PromptItem("ספר לי עובדת טריוויה מפתיעה על האוקיינוס שרוב האנשים לא מכירים.", "he", "trivia"),
    PromptItem("היי, מה נשמע? תן לי המלצה לתחביב חדש שאפשר להתחיל ללמוד בסוף השבוע.", "he", "casual"),
]


# ---------------------------------------------------------------------------
# English prompt builders across 12 categories
# ---------------------------------------------------------------------------
EN_CODING_CONCEPTS = [
    "Python generators and yield",
    "JavaScript closures",
    "SQL window functions",
    "B-trees in databases",
    "REST vs GraphQL APIs",
    "Docker multi-stage builds",
    "Git rebase vs merge",
    "garbage collection vs manual memory management",
    "TCP three-way handshake",
    "consistent hashing",
    "rate limiting with token buckets",
    "CAP theorem in distributed systems",
    "Bloom filters",
    "dependency injection",
    "memoization vs dynamic programming",
    "immutable data structures",
    "WebSockets vs Server-Sent Events",
    "OAuth 2.0 authorization code flow",
    "ACID transactions in PostgreSQL",
    "database indexing pitfalls",
    "race conditions and deadlocks",
    "regular expression backtracking",
    "TypeScript discriminated unions",
    "Rust ownership and borrowing",
    "virtual memory and paging",
    "HTTP/3 and QUIC",
    "circuit breaker pattern in microservices",
    "idempotent API design",
    "binary search edge cases",
    "red-black trees",
    "event-driven architecture",
    "property-based testing",
    "profiling CPU vs memory bottlenecks",
    "zero-downtime database migrations",
    "Redis caching strategies",
    "CORS headers in web browsers",
    "TLS certificate verification",
    "process vs thread isolation",
    "tail call optimization",
    "message queues like Kafka vs RabbitMQ",
]

EN_CODING_STANDALONE = [
    "Write a clean Python function to flatten an arbitrarily nested list without recursion.",
    "How do I debug a memory leak in a long-running Python service?",
    "What makes a great code review comment versus an unhelpful one?",
    "Write a concise SQL query to find the second-highest salary per department.",
    "How should I structure a Python CLI project so it stays maintainable?",
    "Explain why floating-point math gives 0.1 + 0.2 != 0.3 in almost every language.",
    "How do I prevent SQL injection properly in modern backend code?",
    "When is recursion cleaner than iteration, and when does it backfire?",
    "Explain Big-O notation with everyday intuition instead of dry formulas.",
    "What are the best practices for writing meaningful unit tests?",
    "How does Git actually store commits and branches under the hood?",
    "What is the difference between concurrency and parallelism?",
    "How do I design a URL shortener that handles millions of clicks per day?",
    "Explain why premature optimization can hurt a codebase.",
    "Write a Python context manager that measures and logs execution time.",
    "How does a load balancer decide which backend server gets the next request?",
    "What are common mistakes developers make with time zones and timestamps?",
    "How does a compiler differ from an interpreter and a JIT compiler?",
    "Explain the N+1 query problem and how to fix it cleanly.",
    "How do you safely retry failed HTTP requests without causing a thundering herd?",
    "What is the difference between shallow copy and deep copy in Python?",
    "How do environment variables and secret managers keep credentials safe?",
    "Explain how DNS resolution works from typing a URL to getting an IP address.",
    "What is a reverse proxy and why put Nginx in front of an app server?",
    "How do you write a clean LRU cache in Python?",
]

EN_ML_CONCEPTS = [
    "gradient descent with AdamW",
    "vanishing and exploding gradients",
    "batch normalization vs layer normalization vs RMSNorm",
    "Rotary Position Embeddings (RoPE)",
    "FlashAttention",
    "KV cache during LLM inference",
    "quantization (INT8, FP8, NF4, GGUF)",
    "beam search vs top-p nucleus sampling",
    "temperature scaling in LLM decoding",
    "cosine learning rate scheduling with warmup",
    "catastrophic forgetting in fine-tuning",
    "Retrieval-Augmented Generation (RAG)",
    "hybrid search with BM25 and dense embeddings",
    "cross-encoder reranking",
    "contrastive learning and CLIP",
    "diffusion models vs autoregressive models",
    "Mixture of Experts (MoE) architectures",
    "Direct Preference Optimization (DPO)",
    "RLHF and reward hacking",
    "knowledge distillation",
    "bias-variance tradeoff",
    "precision, recall, and F1 score",
    "ROC-AUC vs PR-AUC for imbalanced datasets",
    "cross-validation and data leakage",
    "feature scaling for linear vs tree models",
    "XGBoost vs neural networks on tabular data",
    "wordpiece and BPE tokenization",
    "perplexity as an LLM metric",
    "gradient accumulation and gradient checkpointing",
    "mixed precision training with bfloat16 vs fp16",
    "sliding window attention",
    "speculative decoding",
    "synthetic data curation for post-training",
    "prompt injection defenses",
    "evaluating LLM hallucinations reliably",
]

EN_ML_STANDALONE = [
    "How do I decide between prompting, RAG, and fine-tuning for a new AI product?",
    "Why is bfloat16 preferred over float16 for training modern transformers?",
    "How can I tell if my fine-tuned LLM is overfitting to the training set?",
    "Explain what embeddings actually represent geometrically.",
    "Why does increasing LoRA rank not always improve downstream quality?",
    "What is the difference between pre-training, SFT, and preference alignment?",
    "How does cosine similarity compare to Euclidean distance for text embeddings?",
    "Why do LLMs sometimes struggle with counting letters in a word?",
    "What happens when a learning rate is too high versus too low?",
    "Explain dropout and weight decay as regularization techniques.",
    "How do vision-language models connect image patches to text tokens?",
    "What makes a high-quality fine-tuning dataset beat a 10x larger noisy one?",
    "How do you benchmark inference latency (TTFT vs tokens per second)?",
    "Explain PCA intuitively for dimensionality reduction.",
    "What is label smoothing and when does it help?",
    "Why is assistant-only loss masking important during instruction tuning?",
    "How do embedding models power semantic search?",
    "What is catastrophic collapse in self-supervised learning?",
    "Explain the difference between encoder-only, decoder-only, and encoder-decoder transformers.",
    "How does temperature=0 differ from temperature=0.8 in creative tasks?",
]

EN_SCIENCE_CONCEPTS = [
    "photosynthesis",
    "CRISPR gene editing",
    "black hole event horizons",
    "quantum entanglement",
    "the greenhouse effect",
    "plate tectonics and earthquakes",
    "how mRNA vaccines work",
    "dopamine and reward circuits in the brain",
    "superconductors",
    "nuclear fusion vs nuclear fission",
    "the Doppler effect",
    "circadian rhythms",
    "how GPS satellites rely on relativity",
    "neuroplasticity",
    "osmosis and diffusion in cells",
    "catalysts in chemical reactions",
    "the Coriolis effect",
    "aurora borealis",
    "how batteries store and release energy",
    "sound waves and acoustic resonance",
    "evolution by natural selection",
    "the human microbiome",
    "fiber optic light transmission",
    "entropy and the second law of thermodynamics",
    "dark matter vs dark energy",
    "how semiconductors and transistors work",
    "the immune system's memory cells",
    "bioluminescence in deep-sea creatures",
    "phase transitions like sublimation",
    "how airplanes generate lift",
]

EN_SCIENCE_STANDALONE = [
    "Why is the sky blue during the day and orange-red at sunset?",
    "How do noise-canceling headphones actually erase background sound?",
    "Why does metal feel colder than wood at the exact same room temperature?",
    "How do migrating birds navigate thousands of miles without GPS?",
    "Why does cutting onions make your eyes water, and how do you minimize it?",
    "How do magnets work at the atomic level?",
    "Why does coffee keep us awake chemically?",
    "What causes lightning and thunder during a storm?",
    "How does an MRI machine see inside the human body without X-rays?",
    "Why do we yawn, and why is yawning contagious?",
    "How do solar panels turn sunlight directly into electricity?",
    "Why do helium balloons make your voice sound high-pitched?",
    "What happens inside a microwave oven to heat food so quickly?",
    "Why do stars twinkle while planets usually shine steadily?",
    "How does sunscreen protect skin from UV radiation?",
    "Why is saltwater denser than freshwater?",
    "How do trees transport water up to 100 meters high without a mechanical pump?",
    "What causes a rainbow to form a circular arc?",
    "Why does bread rise when you add yeast?",
    "How does echolocation work in bats and dolphins?",
]

EN_MATH_TOPICS = [
    "Bayes' theorem",
    "the Central Limit Theorem",
    "eigenvalues and eigenvectors",
    "singular value decomposition (SVD)",
    "P vs NP",
    "the law of large numbers",
    "expected value vs median",
    "compound interest and exponential growth",
    "Simpson's paradox",
    "the pigeonhole principle",
    "Fourier transforms",
    "Markov chains",
    "Shannon entropy and information theory",
    "game theory and the Prisoner's Dilemma",
    "graph theory and shortest paths",
    "the golden ratio and Fibonacci numbers",
    "conditional probability",
    "correlation vs causation",
    "normal vs heavy-tailed distributions",
    "linear regression and least squares",
    "modular arithmetic in cryptography",
    "Nash equilibrium",
    "Monte Carlo simulation",
    "A/B testing statistical significance",
    "the birthday paradox",
]

EN_MATH_STANDALONE = [
    "Why is dividing by zero undefined in mathematics?",
    "How can I quickly estimate 15% or 20% tips in my head?",
    "Explain why 0.999... repeating is mathematically equal to 1.",
    "What is the difference between permutations and combinations with a quick example?",
    "How do you calculate the probability of rolling at least one six in four dice rolls?",
    "Why is the square root of 2 irrational?",
    "Explain p-values in plain English without jargon.",
    "How does public-key cryptography use prime numbers?",
    "What is survivorship bias and how does it fool our intuition?",
    "If a price drops 20% and then rises 20%, why aren't you back to the original price?",
    "How do logarithms make huge scales like earthquakes and decibels easier to understand?",
    "Explain what a derivative and an integral mean geometrically.",
    "What is the gambler's fallacy?",
    "Why do mathematicians love Euler's identity?",
    "How does binary counting work for someone learning it for the first time?",
]

EN_COOKING_TOPICS = [
    "searing a steak with a great crust",
    "making silky carbonara without scrambling the eggs",
    "dialing in a balanced espresso shot",
    "baking crusty sourdough bread at home",
    "caramelizing onions properly",
    "making homemade hummus ultra-creamy",
    "balancing salt, fat, acid, and heat",
    "roasting vegetables so they caramelize instead of steaming",
    "making fluffy scrambled eggs",
    "cooking jasmine or basmati rice without mushiness",
    "building a rich vegetable or chicken stock",
    "tempering chocolate cleanly",
    "making crispy pan-seared salmon with crackly skin",
    "stir-frying on a home stove",
    "fermenting quick pickled red onions",
    "making authentic guacamole",
    "emulsifying a vinaigrette that stays together",
    "brewing clean pour-over coffee",
    "choosing and seasoning a cast-iron skillet",
    "making pillowy homemade pizza dough",
    "cooking dry chickpeas from scratch",
    "sharpening and maintaining kitchen knives",
    "toasting whole spices before grinding",
    "making rich French toast without sogginess",
    "whipping up a 15-minute weeknight pasta",
]

EN_COOKING_STANDALONE = [
    "Why does resting meat after cooking make it juicier?",
    "What is the Maillard reaction and how can I use it to make food taste better?",
    "How do I fix a soup that turned out too salty?",
    "What's the difference between baking soda and baking powder?",
    "How do I stop garlic from burning and turning bitter in the pan?",
    "What five pantry staples let you cook a great meal anytime?",
    "Why should you salt pasta water generously?",
    "How can I tell when olive oil is actually fresh and high quality?",
    "What's the secret to crispy homemade falafel that doesn't fall apart?",
    "How do I keep herbs like cilantro and parsley fresh for over a week?",
]

EN_TRAVEL_PLACES = [
    "Tokyo", "Barcelona", "Rome", "Lisbon", "Reykjavik", "Prague",
    "Amsterdam", "New York City", "San Francisco", "London", "Vienna",
    "Athens", "Seoul", "Singapore", "Zurich", "Edinburgh", "Florence",
    "Budapest", "Tel Aviv", "Jerusalem", "Montreal", "Vancouver",
    "Sydney", "Copenhagen", "Stockholm",
]

EN_TRAVEL_STANDALONE = [
    "How do I beat jet lag faster when flying across 8+ time zones?",
    "What's the smartest way to pack light for a 10-day trip with only a carry-on?",
    "How do you find authentic local restaurants instead of tourist traps?",
    "What are the best tips for taking great travel photos with just a smartphone?",
    "How should I plan a scenic road trip without over-scheduling every hour?",
    "What are essential items to keep in a personal item bag on long-haul flights?",
    "How do you stay healthy and energized while traveling for work?",
    "What makes a solo trip feel rewarding rather than lonely?",
    "How do you navigate public transit smoothly in an unfamiliar country?",
    "What are great ways to learn 20 useful phrases before visiting a new country?",
]

EN_HISTORY_TOPICS = [
    "the Library of Alexandria",
    "the Silk Road trade network",
    "the Renaissance in Florence",
    "the Industrial Revolution",
    "the Apollo 11 Moon landing",
    "Alan Turing and breaking Enigma at Bletchley Park",
    "the invention of the World Wide Web",
    "ancient Roman engineering and aqueducts",
    "the discovery of penicillin",
    "the Magna Carta",
    "the Wright brothers' first flight",
    "Ada Lovelace and early computing vision",
    "the golden age of Baghdad's House of Wisdom",
    "the invention of the compass and ocean navigation",
    "the Rosetta Stone and deciphering hieroglyphs",
    "Stoic philosophy from Marcus Aurelius and Seneca",
    "Aristotle vs Plato on knowledge",
    "the Scientific Revolution and Galileo",
    "the invention of the transistor at Bell Labs",
    "the history of zero as a number",
]

EN_HISTORY_STANDALONE = [
    "Why did ancient civilizations almost always flourish near major rivers?",
    "How did sailors measure longitude at sea before modern clocks?",
    "What made the Greek city-states so culturally influential despite their small size?",
    "How did the invention of refrigeration change everyday life and diets?",
    "What is Occam's Razor and how did it originate?",
    "Why was salt once treated almost as valuable as gold?",
    "How did paper travel from ancient China to the rest of the world?",
    "What can Marcus Aurelius's Meditations teach someone living in the 21st century?",
    "How did the telegraph shrink the world before telephones existed?",
    "Why did the Bronze Age collapse intrigue historians for centuries?",
]

EN_PRODUCTIVITY_TOPICS = [
    "deep work without constant notifications",
    "overcoming procrastination on intimidating tasks",
    "running crisp, short meetings that people don't dread",
    "taking notes you actually revisit later",
    "learning a complex technical skill rapidly",
    "time-blocking a chaotic calendar",
    "writing clear, persuasive emails and docs",
    "breaking a huge project into shippable milestones",
    "managing energy instead of just hours",
    "saying no politely to low-impact requests",
    "doing effective weekly reviews",
    "reading non-fiction books so you retain key ideas",
    "building habits that stick past week three",
    "debugging your own workflow bottlenecks",
    "prioritizing when everything feels urgent",
]

EN_EVERYDAY_TOPICS = [
    "sleeping better without relying on heavy supplements",
    "staying consistent with exercise on busy weeks",
    "giving constructive feedback without making people defensive",
    "preparing for an important technical presentation",
    "negotiating calmly and fairly",
    "making tough decisions under uncertainty",
    "keeping your desk and digital files clean",
    "remembering people's names when you meet them",
    "de-escalating a heated disagreement",
    "staying calm before public speaking",
    "building a realistic monthly budget",
    "drinking enough water throughout the day",
    "choosing a good ergonomic chair and monitor setup",
    "improving posture if you sit at a computer all day",
    "recharging mentally after an intense work week",
]

EN_TRIVIA_PROMPTS = [
    "Tell me an astonishing fact about space that sounds fake but is true.",
    "Why are keyboards laid out in QWERTY instead of alphabetical order?",
    "What's the origin of the word 'algorithm'?",
    "Why do octopuses have three hearts and blue blood?",
    "How did the word 'bug' become standard in computer science?",
    "What is the shortest war in recorded history?",
    "Why does honey practically never spoil?",
    "How many time zones does France actually span, and why?",
    "Why are manhole covers usually round?",
    "What's the difference between a fruit and a vegetable botanically vs culinarily?",
    "Why do flamingos stand on one leg?",
    "How did the metric system define the meter originally?",
    "Why are airplane windows rounded instead of square?",
    "What is the Voyager Golden Record?",
    "Why do bananas curve as they grow?",
    "How did Bluetooth get its unusual name?",
    "Why do cats purr?",
    "What makes Venus hotter than Mercury even though Mercury is closer to the Sun?",
    "Why do golf balls have dimples?",
    "What is the story behind the invention of Post-it Notes?",
    "Why is a mile 5,280 feet?",
    "What's the loudest sound ever recorded in modern history?",
    "Why do we clink glasses when making a toast?",
    "How long is a day on Venus compared to its year?",
    "Why do some languages read right-to-left while others read left-to-right?",
    "Why are tennis balls fuzzy and bright optic yellow?",
    "What is the only planet in our solar system that spins clockwise?",
    "Why do ships and airplanes use 'Mayday' as a distress call?",
    "How did the Olympic rings get their five specific colors?",
    "Why does a boomerang come back when thrown properly?",
    "What makes bamboo grow so astonishingly fast compared to trees?",
    "Why do clocks move clockwise in the first place?",
    "How did the sandwich get its name?",
    "Why do fingerprints form unique patterns even in identical twins?",
    "What is the Karman line and why does it mark the edge of space?",
    "Why do we call a computer's main chip a 'silicon' chip?",
    "How do chameleon color changes actually work?",
    "Why are fire trucks traditionally painted red?",
    "What is the oldest continuously operating university in the world?",
    "Why does popcorn pop when heated while regular corn doesn't?",
    "How do astronauts sleep in microgravity without floating away?",
    "Why do onions have layers?",
    "What is the deepest known point in Earth's oceans?",
    "Why is a standard marathon exactly 42.195 kilometers?",
    "How did the '@' symbol get picked for email addresses?",
]

EN_CASUAL_PROMPTS = [
    "Hi there! Who are you and what can you help me with?",
    "Good morning! Give me a quick burst of motivation to tackle today.",
    "Tell me a smart, clean joke that will actually make me smile.",
    "What's a great book or podcast topic for curious minds?",
    "I'm bored during my commute — suggest something interesting to think about.",
    "If you could master any skill overnight, which one would you pick and why?",
    "Give me a quick riddle to stump my friends.",
    "What's an underrated pleasure in everyday life?",
    "Coffee or tea — make the strongest case for both.",
    "Recommend three fun weekend micro-projects I can finish in an afternoon.",
    "How do you stay curious as an adult?",
    "What's one small thing I can learn in 10 minutes that's surprisingly useful?",
    "Write a cheerful Pep Talk for someone about to start a challenging project.",
    "What makes a conversation genuinely memorable?",
    "Dogs or cats — settle the debate diplomatically.",
    "Give me a fun icebreaker question for a team lunch.",
    "What's a classic movie genre that always hits the spot on a Friday night?",
    "If you were stranded on a desert island with 3 books, what kinds would you pick?",
    "Explain why curiosity is basically a superpower.",
    "Say hello in five different languages with a cheerful note.",
    "What's a great board game for smart strategy without taking 4 hours?",
    "How do you turn a mediocre Monday into a surprisingly great day?",
    "Give me a cool shower thought about the universe.",
    "What's a tiny upgrade that makes daily life noticeably nicer?",
    "Who is the sharpest, most impressive mind you can think of?",
    "Summarize what excellence looks like in three sentences.",
    "Tell me something uplifting about human ingenuity.",
    "What's a fun way to celebrate finishing a tough project?",
    "Give me a one-minute mental reset exercise.",
    "Help me pick between learning chess, guitar, or photography.",
    "Hey! How's it going today?",
    "What should I cook tonight if I only have eggs, tomatoes, and bread?",
    "Give me a surprising thought experiment to ponder on a walk.",
    "What's your favorite kind of puzzle and why?",
    "If you had to teach a 10-minute masterclass on anything, what would you pick?",
    "Give me a fun Friday evening plan that doesn't involve endless scrolling.",
    "What's one skill everyone underestimates until they need it?",
    "Tell me a short fun fact about music and the brain.",
    "How do you pick a great gift for someone who seems to have everything?",
    "What's the best way to spend a quiet hour with zero screens?",
    "Give me three quick questions that spark awesome dinner-table conversations.",
    "What's a simple habit that makes mornings way less rushed?",
    "I just finished a big task — hype me up in two sentences!",
    "What makes a hobby genuinely relaxing instead of feeling like homework?",
    "Suggest a themed movie marathon for a cozy weekend.",
    "What's a polite, clever way to wrap up a conversation that's dragging on?",
    "Tell me something cool about how languages evolve over time.",
    "What's the secret to making a great playlist for focus?",
    "Give me a cheerful hello and one unexpected piece of wisdom.",
    "What would you put in a time capsule to be opened in 2100?",
]

EN_CREATIVE_PROMPTS = [
    "Write a witty haiku about debugging code at midnight.",
    "Write a short, punchy toast for a friend launching a brand-new startup.",
    "Explain how electricity flows through a circuit using a creative analogy.",
    "Write a 4-line poem about the joy of a fresh cup of morning coffee.",
    "Give me three clever slogans for a fictional time-travel agency.",
    "Describe a thunderstorm using vivid sensory imagery in one short paragraph.",
    "Explain how the internet works as if you were narrating a heist movie.",
    "Write a motivational micro-story in under 80 words.",
    "Create an analogy comparing a well-structured codebase to a great kitchen.",
    "Write a playful haiku about artificial intelligence and human creativity.",
    "Invent a fun name and tagline for a cozy neighborhood bookstore.",
    "Explain what an API is using a restaurant metaphor.",
    "Write a lighthearted congratulations message for someone who just solved an impossible bug.",
    "Compare learning a new programming language to learning a musical instrument.",
    "Write a clever limerick about neural networks.",
    "Give me a memorable metaphor for compound learning over time.",
    "Write a short speech introducing a legendary keynote speaker.",
    "Describe sunrise over the Mediterranean in three crisp sentences.",
    "Explain version control (Git) using a time-machine analogy.",
    "Write a witty bio line for an engineer who loves building clever tools.",
    "Describe what a brilliant problem-solver feels like in three vivid lines.",
    "Write a playful two-sentence movie trailer voiceover about shipping code on Friday.",
    "Explain how Wi-Fi works as if explaining it to a medieval knight.",
    "Write a clever metaphor comparing curiosity to a compass.",
    "Invent three fun names for a specialty coffee roastery.",
    "Write a crisp thank-you note for a mentor who saved you hours of work.",
    "Describe the feeling of solving a hard puzzle in one poetic sentence.",
    "Explain cloud computing using an analogy anyone's grandparent would love.",
    "Write a short, witty toast for New Year's Eve.",
    "Compare a great algorithm to a well-choreographed dance.",
]


# ---------------------------------------------------------------------------
# Hebrew prompt builders across 12 categories
# ---------------------------------------------------------------------------
HE_CODING_CONCEPTS = [
    "גנרטורים ו-yield בפייתון",
    "Closures ב-JavaScript",
    "פונקציות חלון (Window Functions) ב-SQL",
    "עצי B-Tree במסדי נתונים",
    "ההבדל בין REST ל-GraphQL",
    "בנייה רב-שלבית (Multi-stage builds) ב-Docker",
    "ההבדל בין git rebase ל-git merge",
    "ניהול זיכרון אוטומטי (Garbage Collection) מול ניהול ידני",
    "לחיצת היד המשולשת של TCP",
    "Consistent Hashing במערכות מבוזרות",
    "הגבלת קצב (Rate Limiting) בעזרת Token Bucket",
    "משפט ה-CAP במערכות מבוזרות",
    "מסנני בלום (Bloom Filters)",
    "הזרקת תלויות (Dependency Injection)",
    "Memoization מול תכנות דינמי",
    "מבני נתונים בלתי משתנים (Immutable)",
    "WebSockets מול Server-Sent Events",
    "זרימת OAuth 2.0 Authorization Code",
    "טרנזקציות ACID ב-PostgreSQL",
    "אינדקסים במסדי נתונים ומתי הם דווקא מאטים",
    "תנאי מרוץ (Race Conditions) ו-Deadlocks",
    "ביטויים רגולריים (Regex) ובעיית ה-Backtracking",
    "Discriminated Unions ב-TypeScript",
    "מנגנון ה-Ownership וה-Borrowing ב-Rust",
    "זיכרון וירטואלי ו-Paging",
    "פרוטוקול HTTP/3 ו-QUIC",
    "תבנית Circuit Breaker במיקרו-שירותים",
    "תכנון API אידמפוטנטי",
    "חיפוש בינארי ומקרי הקצה שלו",
    "ארכיטקטורה מונחית אירועים (Event-Driven)",
    "בדיקות מבוססות תכונות (Property-Based Testing)",
    "איתור צווארי בקבוק של CPU מול זיכרון",
    "מיגרציות מסד נתונים ללא השבתה",
    "אסטרטגיות קאשינג עם Redis",
    "כותרות CORS בדפדפנים",
    "אימות תעודות TLS ו-HTTPS",
    "הבדל בין Process ל-Thread",
    "תורי הודעות כמו Kafka מול RabbitMQ",
]

HE_CODING_STANDALONE = [
    "כתוב פונקציה נקייה בפייתון שמשטחת רשימה מקוננת בלי רקורסיה.",
    "איך מאתרים דליפת זיכרון בשירות פייתון שרץ לאורך זמן?",
    "מה הופך הערת Code Review למעולה לעומת הערה מרגיזה?",
    "כתוב שאילתת SQL אלגנטית שמוצאת את המשכורת השנייה בגובהה בכל מחלקה.",
    "איך כדאי לארגן פרויקט CLI בפייתון כדי שיישאר נקי וקל לתחזוקה?",
    "למה בחישובי נקודה צפה 0.1 + 0.2 לא שווה בדיוק 0.3?",
    "איך מגנים נכון מפני SQL Injection בקוד צד שרת מודרני?",
    "מתי רקורסיה עדיפה על לולאה ומתי היא עלולה להפיל את התוכנית?",
    "הסבר סיבוכיות Big-O עם דוגמאות מהיום-יום בלי נוסחאות יבשות.",
    "מה הכללים לכתיבת בדיקות יחידה (Unit Tests) שבאמת עוזרות?",
    "איך Git שומר קומיטים וענפים מתחת למכסה המנוע?",
    "מה ההבדל בין מקביליות (Parallelism) לבו-זמניות (Concurrency)?",
    "איך היית מתכנן מערכת קיצור כתובות (URL Shortener) למיליוני בקשות ביום?",
    "למה אופטימיזציה מוקדמת מדי פוגעת בקוד?",
    "כתוב Context Manager בפייתון שמודד ומדפיס זמן ריצה של בלוק קוד.",
    "איך Load Balancer מחליט לאיזה שרת להעביר את הבקשה הבאה?",
    "אילו טעויות נפוצות מפתחים עושים עם אזורי זמן (Timezones)?",
    "מה ההבדל בין קומפיילר, אינטרפרטר ו-JIT?",
    "הסבר את בעיית N+1 בשאילתות למסד נתונים ואיך פותרים אותה.",
    "איך מבצעים ניסיונות חוזרים (Retries) לבקשות HTTP בצורה בטוחה?",
    "מה ההבדל בין העתקה רדודה (Shallow Copy) לעמוקה (Deep Copy) בפייתון?",
    "איך DNS מתרגם שם דומיין לכתובת IP תוך מילישניות?",
    "מה זה Reverse Proxy ולמה שמים Nginx לפני שרת אפליקציה?",
    "איך מממשים LRU Cache נקי ויעיל בפייתון?",
    "איך כותבים פונקציה בפייתון שמוצאת את כל האנגרמות ברשימת מילים?",
]

HE_ML_CONCEPTS = [
    "ירידת גרדיאנט ואופטימייזר AdamW",
    "היעלמות והתפוצצות גרדיאנטים",
    "BatchNorm מול LayerNorm ו-RMSNorm",
    "קידוד מיקום סיבובי (RoPE)",
    "אלגוריתם FlashAttention",
    "שימוש ב-KV Cache בזמן הרצת מודל שפה",
    "קוונטיזציה של מודלים (INT8, FP8, NF4, GGUF)",
    "Beam Search מול דגימת Top-p",
    "השפעת פרמטר הטמפרטורה ביצירת טקסט",
    "תזמון קצב למידה קוסינוסי עם Warmup",
    "שכחה קטסטרופלית (Catastrophic Forgetting) ב-Fine-Tuning",
    "מערכות RAG לשילוב ידע חיצוני",
    "חיפוש היברידי שמשלב BM25 עם Embeddings",
    "דירוג מחדש בעזרת Cross-Encoder Reranker",
    "למידה קונטרסטיבית ומודל CLIP",
    "מודלי דיפוזיה מול מודלים אוטו-רגרסיביים",
    "ארכיטקטורת Mixture of Experts (MoE)",
    "שיטת Direct Preference Optimization (DPO)",
    "למידת חיזוק ממשוב אנושי (RLHF)",
    "זיקוק ידע (Knowledge Distillation)",
    "הטרייד-אוף בין הטיה לשונות (Bias-Variance)",
    "דיוק, ריקול וציון F1",
    "ROC-AUC מול PR-AUC בדאטה לא מאוזן",
    "אימות צולב (Cross-Validation) וזליגת נתונים",
    "XGBoost מול רשתות נוירונים על נתונים טבלאיים",
    "טוקניזציה בשיטות BPE ו-WordPiece",
    "מדד Perplexity להערכת מודלי שפה",
    "Gradient Accumulation ו-Gradient Checkpointing",
    "אימון בדיוק מעורב עם bfloat16 מול fp16",
    "פענוח ספקולטיבי (Speculative Decoding)",
    "בניית דאטה סינתטי איכותי לאימון מודלים",
    "הגנה מפני Prompt Injection",
    "מדידה והפחתה של הזיות במודלי שפה",
]

HE_ML_STANDALONE = [
    "איך מחליטים מתי להסתפק בפרומפט, מתי לבנות RAG ומתי לעשות Fine-Tuning?",
    "למה bfloat16 עדיף בדרך כלל על float16 באימון טרנספורמרים?",
    "איך מזהים שהמודל שלי עשה Overfitting לסט האימון?",
    "הסבר באינטואיציה מה בעצם מייצגים וקטורי Embeddings.",
    "למה הגדלת ה-rank ב-LoRA לא תמיד משפרת את הביצועים?",
    "מה ההבדל בין Pre-training, ל-SFT ול-Alignment?",
    "מתי עדיף דמיון קוסינוסי על מרחק אוקלידי בחיפוש סמנטי?",
    "למה מודלי שפה מתקשים לפעמים לספור אותיות במילה?",
    "מה קורה כשקצב הלמידה (Learning Rate) גבוה מדי או נמוך מדי?",
    "הסבר Dropout ו-Weight Decay בצורה פשוטה.",
    "איך מודלים מולטי-מודאליים מחברים בין תמונות לטקסט?",
    "למה דאטהסט קטן ומדויק מנצח דאטהסט ענק ומלוכלך?",
    "מה ההבדל בין TTFT לבין קצב טוקנים לשנייה במדידת מהירות מודל?",
    "הסבר PCA לצמצום ממדים בדוגמה ברורה.",
    "למה חשוב לחשב Loss רק על תשובת המודל (Assistant-only masking) באימון שיחתי?",
    "איך מנוע חיפוש סמנטי מבין משמעות ולא רק מילות מפתח?",
    "מה ההבדל בין Encoder-only ל-Decoder-only במודלי Transformer?",
    "איך בחירת הטמפרטורה משנה את היצירתיות והדיוק של התשובה?",
]

HE_SCIENCE_CONCEPTS = [
    "פוטוסינתזה בצמחים",
    "עריכה גנטית בשיטת CRISPR",
    "אופק האירועים של חור שחור",
    "שזירה קוונטית",
    "אפקט החממה",
    "טקטוניקת הלוחות ורעידות אדמה",
    "איך עובדים חיסוני mRNA",
    "דופמין ומערכת התגמול במוח",
    "מוליכי-על",
    "היתוך גרעיני מול ביקוע גרעיני",
    "אפקט דופלר",
    "השעון הביולוגי (מקצב צירקדי)",
    "איך לווייני GPS תלויים בתורת היחסות",
    "גמישות מוחית (נוירופלסטיות)",
    "אוסמוזה ודיפוזיה בתאים",
    "זרזים בתגובות כימיות",
    "אפקט קוריוליס",
    "זוהר הקוטב הצפוני",
    "איך סוללות ליתיום-יון אוגרות ומשחררות אנרגיה",
    "גלי קול ותהודה אקוסטית",
    "ברירה טבעית ואבולוציה",
    "המיקרוביום האנושי",
    "העברת מידע בסיבים אופטיים",
    "אנטרופיה והחוק השני של התרמודינמיקה",
    "חומר אפל מול אנרגיה אפלה",
    "איך עובדים מוליכים למחצה וטרנזיסטורים",
    "תאי זיכרון במערכת החיסון",
    "ביולומינסנציה ביצורי מעמקים",
    "איך כנפי מטוס יוצרות כוח עילוי",
]

HE_SCIENCE_STANDALONE = [
    "למה השמיים כחולים ביום ואדומים-כתומים בשקיעה?",
    "איך אוזניות מבטלות רעשים מצליחות להעלים רעש סביבתי?",
    "למה מתכת מרגישה קרה יותר מעץ למרות ששתיהן באותה טמפרטורת חדר?",
    "איך ציפורים נודדות מנווטות אלפי קילומטרים בלי GPS?",
    "למה חיתוך בצל גורם לדמעות ואיך מפחיתים את זה?",
    "איך מגנט עובד ברמה האטומית?",
    "מה הקפאין עושה במוח שגורם לנו להרגיש ערניים?",
    "איך נוצרים ברקים ורעמים בסופה?",
    "איך מכשיר MRI מצלם את הגוף מבפנים בלי קרינת רנטגן?",
    "למה פיהוק הוא מדבק כל כך?",
    "איך פאנל סולארי הופך אור שמש לחשמל?",
    "למה הליום משנה את הקול שלנו לגבוה ומצחיק?",
    "איך מיקרוגל מחמם אוכל מבפנים כל כך מהר?",
    "למה כוכבים מנצנצים בשמיים בעוד כוכבי לכת זוהרים יציב?",
    "איך קרם הגנה מגן על העור מקרינת UV?",
    "איך עצים גבוהים מצליחים להעלות מים לגובה של עשרות מטרים?",
    "איך נוצרת קשת בענן אחרי הגשם?",
    "למה שמרים גורמים לבצק לתפוח?",
    "איך עטלפים ודולפינים משתמשים באקולוקציה כדי לנווט?",
    "למה הים מלוח אבל הנהרות מתוקים?",
]

HE_MATH_TOPICS = [
    "חוק בייס",
    "משפט הגבול המרכזי",
    "ערכים עצמיים ווקטורים עצמיים",
    "פירוק SVD",
    "בעיית P מול NP",
    "חוק המספרים הגדולים",
    "תוחלת מול חציון",
    "ריבית דריבית וצמיחה מעריכית",
    "פרדוקס סימפסון",
    "עקרון שובך היונים",
    "התמרת פורייה",
    "שרשראות מרקוב",
    "אנטרופיית שאנון ותורת האינפורמציה",
    "דילמת האסיר בתורת המשחקים",
    "תורת הגרפים ומציאת מסלול קצר ביותר",
    "יחס הזהב וסדרת פיבונאצ'י",
    "הסתברות מותנית",
    "מתאם מול סיבתיות",
    "התפלגות נורמלית מול זנבות כבדים",
    "רגרסיה לינארית ושיטת הריבועים הפחותים",
    "חשבון מודולרי בהצפנה",
    "שיווי משקל נאש",
    "סימולציית מונטה קרלו",
    "מובהקות סטטיסטית ב-A/B Testing",
]

HE_MATH_STANDALONE = [
    "למה אסור לחלק באפס במתמטיקה?",
    "איך מחשבים טיפ של 12% או 15% בראש תוך שניות?",
    "למה 0.999... אינסופי שווה בדיוק ל-1?",
    "מה ההבדל בין תמורות לצירופים בקומבינטוריקה?",
    "מה הסיכוי לקבל לפחות שש אחד בארבע הטלות של קובייה?",
    "למה שורש 2 הוא מספר אי-רציונלי?",
    "הסבר מה זה p-value בשפה פשוטה שכל אחד יכול להבין.",
    "איך הצפנת מפתח ציבורי משתמשת במספרים ראשוניים?",
    "מה זו הטיית השורדים ואיך היא מתעתעת בנו?",
    "אם מחיר ירד ב-20% ואז עלה ב-20%, למה לא חזרנו למחיר המקורי?",
    "איך לוגריתמים עוזרים לנו להבין סולמות ענקיים כמו רעידות אדמה?",
    "מה המשמעות הגאומטרית של נגזרת ושל אינטגרל?",
    "מהו כשל המהמר?",
    "איך עובדת שיטת הספירה הבינארית למי שלומד אותה לראשונה?",
]

HE_COOKING_TOPICS = [
    "צריבת סטייק מושלם במחבת בבית",
    "הכנת פסטה קרבונרה קרמית בלי שהביצים יהפכו לחביתה",
    "כיוון שוט אספרסו מאוזן בבית",
    "אפיית לחם מחמצת פריך בתנור ביתי",
    "קרמול בצל כמו במסעדה",
    "הכנת חומוס ביתי חלק וקרמי במיוחד",
    "איזון בין מלח, שומן, חמיצות וחום בבישול",
    "צליית ירקות בתנור שייצאו מקורמלים ולא רכים מדי",
    "הכנת ביצה מקושקשת אוורירית ועשירה",
    "בישול אורז אחד-אחד בלי שיידבק",
    "הכנת ציר ירקות עשיר מאפס",
    "צריבת פילה סלמון עם עור פריך במיוחד",
    "הקפצה בסגנון אסייתי על כיריים ביתיות",
    "הכנת בצל סגול כבוש מהיר",
    "הכנת גוואקמולי טרי ומאוזן",
    "הכנת רוטב ויניגרט שלא מתפרק",
    "חליטת קפה פילטר (Pour-Over) נקייה",
    "שימוש ותחזוקה של מחבת ברזל יצוק",
    "הכנת בצק פיצה ביתי אוורירי",
    "בישול גרגירי חומוס יבשים מהתחלה",
    "השחזה ושמירה על סכיני מטבח",
    "קליית תבלינים שלמים לפני טחינה",
    "הכנת פלאפל ביתי פריך שלא מתפרק בטיגון",
    "ארוחת פסטה מעולה ב-15 דקות באמצע השבוע",
]

HE_COOKING_STANDALONE = [
    "למה חשוב לתת לבשר לנוח כמה דקות אחרי הצלייה?",
    "מהי תגובת מאיאר ואיך מנצלים אותה כדי להוציא יותר טעם מהאוכל?",
    "איך מתקנים מרק שיצא מלוח מדי?",
    "מה ההבדל בין סודה לשתייה לאבקת אפייה?",
    "איך מונעים משום להישרף ולקבל טעם מר במחבת?",
    "אילו חמישה מצרכים במזווה תמיד מצילים ארוחת ערב?",
    "למה כדאי להמליח בנדיבות את מי הפסטה?",
    "איך מזהים שמן זית איכותי וטרי באמת?",
    "איך שומרים על כוסברה ופטרוזיליה טריות במקרר ליותר משבוע?",
    "מה הסוד לצ'יפס ביתי פריך מבחוץ ורך מבפנים?",
]

HE_TRAVEL_PLACES = [
    "טוקיו", "ברצלונה", "רומא", "קיוטו", "רייקיאוויק", "פראג",
    "אמסטרדם", "ניו יורק", "סן פרנסיסקו", "לונדון", "וינה",
    "אתונה", "סיאול", "סינגפור", "ציריך", "אדינבורו", "פירנצה",
    "בודפשט", "תל אביב", "ירושלים", "מונטריאול", "סידני",
    "קופנהגן", "שטוקהולם",
]

HE_TRAVEL_STANDALONE = [
    "איך מתאוששים מהר יותר מג'ט לג בטיסה ארוכה?",
    "איך אורזים חכם לטיול של עשרה ימים רק עם טרולי?",
    "איך מוצאים מסעדות מקומיות אמיתיות ומתחמקים ממלכודות תיירים?",
    "מה הטיפים הכי טובים לצילום טיולים מרשים עם סמארטפון?",
    "איך מתכננים טיול רכב (Road Trip) כיפי בלי להעמיס יותר מדי?",
    "מה חובה לקחת בתיק הגב לטיסה טרנס-אטלנטית?",
    "איך שומרים על אנרגיה וכושר בזמן נסיעות ארוכות?",
    "איך מסתדרים בקלות עם תחבורה ציבורית במדינה זרה?",
    "מה הופך טיול סולו לחוויה מעצימה ולא בודדה?",
    "איך לומדים במהירות 20 משפטים שימושיים לפני טיסה לחו\"ל?",
]

HE_HISTORY_TOPICS = [
    "הספרייה הגדולה של אלכסנדריה",
    "דרך המשי והמסחר העתיק",
    "תקופת הרנסנס בפירנצה",
    "המהפכה התעשייתית",
    "הנחיתה של אפולו 11 על הירח",
    "אלן טיורינג ופיצוח האניגמה",
    "המצאת הרשת העולמית (World Wide Web)",
    "ההנדסה הרומית ואמות המים",
    "גילוי הפניצילין",
    "המגנה כרטה",
    "הטיסה הראשונה של האחים רייט",
    "עדה לאבלייס והחזון המוקדם של המחשוב",
    "בית החוכמה בבגדאד בימי הביניים",
    "המצאת המצפן והניווט הימי",
    "אבן רוזטה ופענוח ההירוגליפים",
    "הפילוסופיה הסטואית של מרקוס אורליוס וסנקה",
    "אריסטו מול אפלטון",
    "המהפכה המדעית וגלילאו גליליי",
    "המצאת הטרנזיסטור במעבדות בל",
    "ההיסטוריה של הספרה אפס",
]

HE_HISTORY_STANDALONE = [
    "למה כמעט כל הציוויליזציות העתיקות צמחו ליד נהרות גדולים?",
    "איך מלחים הצליחו לנווט באוקיינוס לפני שהיו שעונים מדויקים?",
    "איך המצאת הקירור והמקרר שינתה את העולם?",
    "מהו תערו של אוקאם ומאיפה הגיע הרעיון?",
    "למה מלח היה פעם יקר כמעט כמו זהב?",
    "איך הנייר התפשט מסין העתיקה לכל העולם?",
    "מה אפשר ללמוד מ'מחשבות לעצמי' של מרקוס אורליוס גם היום?",
    "איך הטלגרף כיווץ את העולם לפני עידן הטלפון?",
    "איך המצאת הדפוס שינתה את הפצת הידע באירופה?",
    "למה ערי המדינה ביוון העתיקה השפיעו כל כך על התרבות המערבית?",
]

HE_PRODUCTIVITY_TOPICS = [
    "עבודה עמוקה (Deep Work) בלי הסחות דעת",
    "התגברות על דחיינות מול משימות גדולות",
    "ניהול ישיבות קצרות וממוקדות שבאמת מזיזות דברים",
    "כתיבת סיכומים והערות שבאמת חוזרים אליהם",
    "למידה מהירה של מיומנות טכנית חדשה",
    "תכנון יומן בשיטת Time-Blocking",
    "כתיבת מסמכים ומיילים חדים וברורים",
    "פירוק פרויקט ענק לאבני דרך קטנות",
    "ניהול אנרגיה לאורך היום ולא רק ניהול זמן",
    "לומר 'לא' בנימוס למשימות בעלות ערך נמוך",
    "סיכום שבועי אפקטיבי",
    "קריאת ספרי עיון כך שהתובנות באמת יישארו בראש",
    "בניית הרגלים שמחזיקים מעמד מעבר לחודש הראשון",
    "קביעת סדרי עדיפויות כשהכול מרגיש דחוף",
]

HE_EVERYDAY_TOPICS = [
    "שיפור איכות השינה בצורה טבעית",
    "שמירה על שגרת אימונים גם בשבועות עמוסים",
    "מתן משוב בונה בלי לגרום לצד השני להתגונן",
    "הכנה למצגת טכנית חשובה",
    "ניהול משא ומתן רגוע והוגן",
    "קבלת החלטות טובות בתנאי אי-ודאות",
    "שמירה על סדר בשולחן העבודה ובקבצים הדיגיטליים",
    "איך זוכרים שמות של אנשים חדשים שפוגשים",
    "הרגעת ויכוח טעון בצורה חכמה",
    "התמודדות עם התרגשות לפני עמידה מול קהל",
    "בניית תקציב חודשי ריאלי",
    "שיפור היציבה כשעובדים שעות מול מחשב",
    "התאוששות מנטלית אחרי שבוע אינטנסיבי",
    "בחירת כיסא וסידור מסך ארגונומי לעבודה",
]

HE_TRIVIA_PROMPTS = [
    "ספר לי עובדה מדהימה על החלל שנשמעת לא הגיונית אבל היא אמיתית.",
    "למה המקלדת מסודרת לפי QWERTY ולא לפי סדר האלפבית?",
    "מאיפה הגיעה המילה 'אלגוריתם'?",
    "למה לתמנון יש שלושה לבבות ודם כחול?",
    "איך המילה 'באג' נכנסה לעולם המחשבים?",
    "מה הייתה המלחמה הקצרה ביותר בהיסטוריה המתועדת?",
    "למה דבש כמעט לעולם לא מתקלקל?",
    "למה מכסי ביוב ברחוב הם כמעט תמיד עגולים?",
    "מה ההבדל בין פרי לירק מבחינה בוטנית מול מטבחית?",
    "למה פלמינגו עומד על רגל אחת?",
    "למה חלונות של מטוס הם מעוגלים ולא מרובעים?",
    "מהו תקליט הזהב של חללית וויאג'ר?",
    "למה בננות גדלות בצורה מעוקלת?",
    "איך טכנולוגיית Bluetooth קיבלה את השם המוזר שלה?",
    "למה חתולים מגרגרים?",
    "למה נוגה חם יותר מכוכב חמה למרות שהוא רחוק יותר מהשמש?",
    "למה יש גומות קטנות על כדור גולף?",
    "מה הסיפור מאחורי המצאת הפתקיות הנדבקות (Post-it)?",
    "כמה זמן נמשכת יממה בנוגה לעומת השנה שלו?",
    "למה יש שפות שנכתבות מימין לשמאל ואחרות משמאל לימין?",
    "למה קלינקס או משיקים כוסות כשעושים 'לחיים'?",
    "איך הגדירו במקור את האורך של מטר אחד?",
    "מהי העובדה הכי מפתיעה על המוח האנושי?",
    "למה צפירת אמבולנס משנה צליל כשהיא חולפת לידנו?",
    "למה לשעונים יש 60 שניות בדקה ו-60 דקות בשעה?",
    "למה כדורי טניס הם שעירים ובצבע צהוב-ירוק זוהר?",
    "למה מטוסים וספינות משתמשים בקריאת המצוקה 'Mayday'?",
    "איך נבחרו חמשת הצבעים של הטבעות האולימפיות?",
    "למה בומרנג חוזר כשזורקים אותו נכון?",
    "למה במבוק צומח מהר כל כך לעומת עצים רגילים?",
    "למה מחוגי השעון זזים דווקא עם כיוון השעון?",
    "איך הסנדוויץ' קיבל את השם שלו?",
    "למה גם לתאומים זהים יש טביעות אצבע שונות?",
    "מהו קו קרמן ולמה הוא נחשב לגבול החלל?",
    "איך זיקית באמת משנה את הצבע שלה?",
    "למה כבאיות צבועות באופן מסורתי באדום?",
    "מהי האוניברסיטה העתיקה בעולם שעדיין פועלת ברציפות?",
    "למה גרעיני פופקורן מתפוצצים בחום בעוד תירס רגיל לא?",
    "איך אסטרונאוטים ישנים בחלל בלי לרחף לכל כיוון?",
    "מהי הנקודה העמוקה ביותר הידועה באוקיינוסים?",
    "למה מרתון רשמי הוא בדיוק 42.195 קילומטרים?",
    "איך נבחר הסימן '@' לכתובות אימייל?",
    "למה שבבי מחשב מיוצרים דווקא מסיליקון?",
    "איזו חיה יכולה לישון עם חצי מוח ער?",
    "למה שוקולד מריר שונה כל כך בטעם משוקולד חלב?",
]

HE_CASUAL_PROMPTS = [
    "היי! מי אתה ובמה אתה יכול לעזור לי?",
    "בוקר טוב! תן לי משפט קצר שיתניע לי את היום באנרגיה טובה.",
    "ספר לי בדיחה חכמה ונקייה שבאמת תגרום לי לחייך.",
    "על איזה נושא מרתק כדאי לי לשמוע פודקאסט בדרך?",
    "משעמם לי בנסיעה — תן לי רעיון מעניין לחשוב עליו.",
    "אם יכולת לשלוט במיומנות אחת בן לילה, מה היית בוחר ולמה?",
    "תן לי חידה קצרה וחכמה שאוכל לאתגר איתה חברים.",
    "מה הנאה קטנה ומוערכת בחסר בחיי היום-יום?",
    "קפה או תה — תן טיעון חזק לטובת כל אחד.",
    "תציע שלושה מיני-פרויקטים כיפיים שאפשר לסיים בשבת אחר הצהריים.",
    "איך שומרים על סקרנות אמיתית גם כבוגרים?",
    "מה דבר קטן שאפשר ללמוד ב-10 דקות והוא שימושי להפתיע?",
    "כתוב לי שיחת עידוד קצרה לפני תחילת פרויקט מאתגר.",
    "מה הופך שיחה רגילה לשיחה שזוכרים הרבה זמן?",
    "כלבים או חתולים — תכריע בדיפלומטיות.",
    "תן לי שאלת שבירת קרח כיפית לארוחת צהריים עם צוות.",
    "איזה משחק קופסה משלב אסטרטגיה חכמה בלי להימרח ארבע שעות?",
    "איך הופכים יום ראשון עייף ליום מפתיע לטובה?",
    "תן לי מחשבת מקלחת מגניבה על היקום.",
    "מה שדרוג קטן שמשפר משמעותית את איכות החיים היומיומית?",
    "מי האדם הכי חד ומבריק שאתה חושב עליו?",
    "סכם בשלושה משפטים איך נראית מצוינות אמיתית.",
    "ספר לי משהו מעודד על כושר ההמצאה האנושי.",
    "מה דרך כיפית לחגוג סיום של פרויקט קשה?",
    "תן לי תרגיל ריענון מנטלי של דקה אחת.",
    "תעזור לי לבחור בין ללמוד שחמט, גיטרה או צילום.",
    "תגיד שלום בחמש שפות שונות עם חיוך.",
    "איזה סוג סרט תמיד מתאים לערב שישי רגוע?",
    "מה הופך שאלה טובה לכזאת שפותחת אופקים?",
    "תן לי טיפ אחד קטן שמשדרג כל יום עבודה.",
    "היי! מה קורה היום?",
    "מה אפשר להכין לארוחת ערב אם יש לי רק ביצים, עגבניות ולחם?",
    "תן לי ניסוי מחשבתי מגניב לחשוב עליו בהליכה.",
    "איזה סוג חידות אתה הכי אוהב ולמה?",
    "אם היית צריך להעביר שיעור קצר של 10 דקות על כל נושא בעולם, מה היית בוחר?",
    "תן לי רעיון לערב שישי כיפי בלי גלילה אינסופית בטלפון.",
    "מהי מיומנות אחת שאנשים מזלזלים בה עד שהם ממש צריכים אותה?",
    "ספר לי עובדה קצרה ומגניבה על מוזיקה והמוח.",
    "איך בוחרים מתנה מעולה למישהו שנראה שכבר יש לו הכול?",
    "מה הדרך הכי טובה לבלות שעה שקטה לגמרי בלי מסכים?",
    "תן לי שלוש שאלות שמציתות שיחה מעולה בארוחת ערב.",
    "מה הרגל קטן שהופך את הבוקר להרבה פחות לחוץ?",
    "סיימתי הרגע משימה ענקית — תרים לי בשני משפטים!",
    "מה הופך תחביב למרגיע באמת במקום להרגיש כמו שיעורי בית?",
    "תציע מרתון סרטים לפי נושא לסוף שבוע ביתי.",
    "ספר לי משהו מגניב על איך שפות משתנות ומתפתחות עם הזמן.",
    "מה הסוד לבניית פלייליסט מעולה לריכוז?",
    "תן לי שלום חם ותובנה אחת לא צפויה להיום.",
    "מה היית מכניס לקפסולת זמן שתיפתח בשנת 2100?",
    "איך מרגיעים את הראש כשיש מיליון מחשבות במקביל?",
]

HE_CREATIVE_PROMPTS = [
    "כתוב הייקו שנון על דיבאגינג של קוד בחצות.",
    "כתוב ברכה קצרה ומחויכת לחבר שמשיק פרויקט חדש.",
    "הסבר איך זרם חשמלי עובד בעזרת אנלוגיה יצירתית.",
    "כתוב שיר קצר של ארבע שורות על הכיף של כוס קפה ראשונה בבוקר.",
    "המצא שלושה סלוגנים שנונים לסוכנות נסיעות בזמן.",
    "תאר סופת רעמים בפסקה קצרה ומלאת דמיון.",
    "הסבר איך האינטרנט עובד כאילו אתה מקריין סרט אקשן.",
    "כתוב סיפורון מוטיבציה קצר בפחות מ-70 מילים.",
    "צור אנלוגיה שמשווה קוד מסודר למטבח של שף מעולה.",
    "כתוב הייקו משעשע על בינה מלאכותית ויצירתיות אנושית.",
    "המצא שם וסלוגן מגניב לחנות ספרים שכונתית חמימה.",
    "הסבר מה זה API בעזרת מטאפורה של מסעדה.",
    "כתוב הודעת מזל טוב קלילה למישהו שפתר באג בלתי אפשרי.",
    "השווה למידה של שפת תכנות חדשה ללמידת כלי נגינה.",
    "תן מטאפורה זכירה לאפקט של למידה מצטברת לאורך שנים.",
    "כתוב פתיחה קצרה להצגת מרצה אורח אגדי בכנס.",
    "תאר זריחה מעל הים התיכון בשלושה משפטים חדים.",
    "הסבר ניהול גרסאות (Git) בעזרת מטאפורה של מכונת זמן.",
    "כתוב משפט ביו שנון למהנדס שאוהב לבנות כלים חכמים.",
    "תאר בשני משפטים איך מרגיש הרגע שבו פתרון אלגנטי פשוט מתחבר.",
    "תאר בשלוש שורות חדות איך נראה פותר בעיות מבריק בפעולה.",
    "כתוב קריינות טריילר מצחיקה של שני משפטים על העלאת קוד לפרודקשן ביום חמישי.",
    "הסבר איך Wi-Fi עובד כאילו אתה מסביר לאביר מימי הביניים.",
    "כתוב מטאפורה שנונה שמשווה סקרנות למצפן.",
    "המצא שלושה שמות מדליקים לבית קליית קפה שכונתי.",
    "כתוב הודעת תודה קצרה וחמה למנטור שחסך לך שעות של עבודה.",
    "תאר במשפט אחד פיוטי את ההרגשה של פיצוח חידה קשה.",
    "הסבר מחשוב ענן בעזרת אנלוגיה שגם סבתא תאהב.",
    "כתוב ברכה שנונה וקצרה לשנה חדשה.",
    "השווה אלגוריתם אלגנטי לריקוד מתואם היטב.",
    "כתוב פוסט קצר וחכם על היופי שבפשטות הנדסית.",
    "תאר כוס קפה קר ביום קיץ ישראלי בשני משפטים צבעוניים.",
    "כתוב מוטו קצר ומעורר השראה לצוות שאוהב לבנות דברים חדשים.",
    "הסבר למה סבלנות וחדות מחשבה הולכות יד ביד באנלוגיה אחת.",
]


def _expand_templates(
    items: list[str],
    templates: list[str],
    lang: str,
    category: str,
    rng: random.Random,
    per_item: int = 2,
) -> list[PromptItem]:
    out: list[PromptItem] = []
    for item in items:
        chosen = rng.sample(templates, k=min(per_item, len(templates)))
        for tmpl in chosen:
            out.append(PromptItem(tmpl.format(x=item), lang, category))
    return out


def build_prompt_bank(seed: int = 42) -> list[PromptItem]:
    """Build 2,100+ distinct, deduplicated bilingual prompts disjoint from EVAL_PROMPTS."""
    rng = random.Random(seed)
    prompts: list[PromptItem] = []

    # --- English ---
    en_coding_tmpls = [
        "Explain {x} clearly with a practical example.",
        "What is the most common mistake developers make with {x}, and how do you avoid it?",
        "How does {x} work under the hood, in plain English?",
        "When should an engineer reach for {x} versus a simpler alternative?",
        "Give me a crisp mental model for mastering {x}.",
    ]
    prompts += _expand_templates(EN_CODING_CONCEPTS, en_coding_tmpls, "en", "coding", rng, per_item=3)
    prompts += [PromptItem(p, "en", "coding") for p in EN_CODING_STANDALONE]

    en_ml_tmpls = [
        "Explain {x} intuitively and why it matters in modern AI.",
        "What practical trade-offs come with {x}?",
        "Break down {x} so an engineer can apply it right away.",
        "What's a subtle pitfall people miss when working with {x}?",
    ]
    prompts += _expand_templates(EN_ML_CONCEPTS, en_ml_tmpls, "en", "ml_ai", rng, per_item=3)
    prompts += [PromptItem(p, "en", "ml_ai") for p in EN_ML_STANDALONE]

    en_sci_tmpls = [
        "Explain {x} in a vivid, easy-to-remember way.",
        "What is the most fascinating thing about {x}?",
        "How does {x} actually work at a fundamental level?",
        "Give me a quick, clear explanation of {x} for a curious adult.",
    ]
    prompts += _expand_templates(EN_SCIENCE_CONCEPTS, en_sci_tmpls, "en", "science", rng, per_item=3)
    prompts += [PromptItem(p, "en", "science") for p in EN_SCIENCE_STANDALONE]

    en_math_tmpls = [
        "Explain {x} intuitively with a real-world example.",
        "Why is {x} so surprisingly useful outside the classroom?",
        "Walk me through {x} without burying it in heavy notation.",
        "How would you explain {x} to a sharp friend over coffee?",
    ]
    prompts += _expand_templates(EN_MATH_TOPICS, en_math_tmpls, "en", "math", rng, per_item=3)
    prompts += [PromptItem(p, "en", "math") for p in EN_MATH_STANDALONE]

    en_cook_tmpls = [
        "What's the best technique for {x}?",
        "Give me three pro tips for {x} without overcomplicating it.",
        "What mistake ruins {x}, and how do I nail it every time?",
    ]
    prompts += _expand_templates(EN_COOKING_TOPICS, en_cook_tmpls, "en", "cooking", rng, per_item=3)
    prompts += [PromptItem(p, "en", "cooking") for p in EN_COOKING_STANDALONE]

    en_travel_tmpls = [
        "Suggest a smart 3-day itinerary for {x} mixing highlights and local gems.",
        "What are the best local food experiences and neighborhoods to explore in {x}?",
        "Give me practical insider tips for visiting {x} for the first time.",
    ]
    prompts += _expand_templates(EN_TRAVEL_PLACES, en_travel_tmpls, "en", "travel", rng, per_item=3)
    prompts += [PromptItem(p, "en", "travel") for p in EN_TRAVEL_STANDALONE]

    en_hist_tmpls = [
        "Tell the story of {x} and why it still matters today.",
        "What's a surprising angle about {x} that textbooks often gloss over?",
        "Summarize the lasting impact of {x} in a memorable way.",
    ]
    prompts += _expand_templates(EN_HISTORY_TOPICS, en_hist_tmpls, "en", "history", rng, per_item=3)
    prompts += [PromptItem(p, "en", "history") for p in EN_HISTORY_STANDALONE]

    en_prod_tmpls = [
        "Give me a realistic, no-fluff system for {x}.",
        "What actually works for {x} when life gets busy?",
        "Share three high-leverage tips for {x}.",
        "Why do most people struggle with {x}, and what fixes it?",
    ]
    prompts += _expand_templates(EN_PRODUCTIVITY_TOPICS, en_prod_tmpls, "en", "productivity", rng, per_item=4)

    en_everyday_tmpls = [
        "What's practical, evidence-backed advice for {x}?",
        "Give me three actionable tips for {x}.",
        "How can someone get noticeably better at {x} this month?",
        "What's the simplest effective approach to {x}?",
    ]
    prompts += _expand_templates(EN_EVERYDAY_TOPICS, en_everyday_tmpls, "en", "everyday", rng, per_item=4)

    prompts += [PromptItem(p, "en", "trivia") for p in EN_TRIVIA_PROMPTS]
    prompts += [PromptItem(p, "en", "casual") for p in EN_CASUAL_PROMPTS]
    prompts += [PromptItem(p, "en", "creative") for p in EN_CREATIVE_PROMPTS]

    # Extra cross-topic English comparison & ELI5 prompts for even richer diversity
    en_comparisons = [
        ("SQL", "NoSQL", "coding"),
        ("Docker containers", "virtual machines", "coding"),
        ("TCP", "UDP", "coding"),
        ("Python", "Go", "coding"),
        ("RAG", "fine-tuning", "ml_ai"),
        ("LoRA", "full fine-tuning", "ml_ai"),
        ("supervised learning", "reinforcement learning", "ml_ai"),
        ("L1 regularization", "L2 regularization", "ml_ai"),
        ("atoms", "molecules", "science"),
        ("weather", "climate", "science"),
        ("mitosis", "meiosis", "science"),
        ("AC electricity", "DC electricity", "science"),
        ("mean", "median", "math"),
        ("variance", "standard deviation", "math"),
        ("precision", "accuracy", "math"),
        ("olive oil", "butter in cooking", "cooking"),
        ("espresso", "cold brew", "cooking"),
        ("sautéing", "braising", "cooking"),
        ("stoicism", "epicureanism", "history"),
        ("tactics", "strategy", "productivity"),
        ("efficiency", "effectiveness", "productivity"),
        ("burnout", "ordinary fatigue", "everyday"),
        ("mentoring", "coaching", "everyday"),
        ("short-term memory", "working memory", "science"),
        ("symphony", "jazz improvisation", "creative"),
    ]
    for a, b, cat in en_comparisons:
        prompts.append(PromptItem(f"Compare {a} and {b} clearly, and explain when each shines.", "en", cat))
        prompts.append(PromptItem(f"Explain the difference between {a} and {b} like I'm a curious beginner.", "en", cat))

    # --- Hebrew ---
    he_coding_tmpls = [
        "הסבר בצורה ברורה ומעשית על {x}.",
        "מה הטעות הכי נפוצה שמפתחים עושים עם {x}, ואיך נמנעים ממנה?",
        "איך {x} עובד מתחת למכסה המנוע בשפה פשוטה?",
        "מתי באמת כדאי להשתמש ב{x} ומתי עדיף פתרון פשוט יותר?",
        "תן לי מודל מנטלי חד וברור כדי לשלוט ב{x}.",
    ]
    prompts += _expand_templates(HE_CODING_CONCEPTS, he_coding_tmpls, "he", "coding", rng, per_item=3)
    prompts += [PromptItem(p, "he", "coding") for p in HE_CODING_STANDALONE]

    he_ml_tmpls = [
        "הסבר באינטואיציה על {x} ולמה זה חשוב בעולם ה-AI.",
        "אילו יתרונות ומגבלות יש כשעובדים עם {x}?",
        "פרק את הנושא של {x} להסבר פרקטי שמהנדס יכול ליישם מיד.",
        "מה נקודה עדינה שהרבה אנשים מפספסים בנוגע ל{x}?",
    ]
    prompts += _expand_templates(HE_ML_CONCEPTS, he_ml_tmpls, "he", "ml_ai", rng, per_item=3)
    prompts += [PromptItem(p, "he", "ml_ai") for p in HE_ML_STANDALONE]

    he_sci_tmpls = [
        "הסבר על {x} בצורה מרתקת וקלה לזכירה.",
        "מה הדבר הכי מפתיע ומעניין לגבי {x}?",
        "איך {x} פועל בעצם ברמה העקרונית?",
        "תן הסבר קצר וברור על {x} לקורא סקרן.",
    ]
    prompts += _expand_templates(HE_SCIENCE_CONCEPTS, he_sci_tmpls, "he", "science", rng, per_item=3)
    prompts += [PromptItem(p, "he", "science") for p in HE_SCIENCE_STANDALONE]

    he_math_tmpls = [
        "הסבר באינטואיציה את {x} עם דוגמה מהחיים.",
        "למה {x} כל כך שימושי גם מחוץ לשיעורי מתמטיקה?",
        "תסביר את {x} בלי לטבוע בנוסחאות כבדות.",
        "איך היית מסביר את {x} לחבר חד על כוס קפה?",
    ]
    prompts += _expand_templates(HE_MATH_TOPICS, he_math_tmpls, "he", "math", rng, per_item=3)
    prompts += [PromptItem(p, "he", "math") for p in HE_MATH_STANDALONE]

    he_cook_tmpls = [
        "מה הטכניקה הכי טובה עבור {x}?",
        "תן לי שלושה טיפים של מקצוענים עבור {x} בלי לסבך.",
        "איזו טעות הורסת {x}, ואיך מצליחים בזה כל פעם מחדש?",
    ]
    prompts += _expand_templates(HE_COOKING_TOPICS, he_cook_tmpls, "he", "cooking", rng, per_item=3)
    prompts += [PromptItem(p, "he", "cooking") for p in HE_COOKING_STANDALONE]

    he_travel_tmpls = [
        "בנה מסלול חכם לשלושה ימים ב{x} שמשלב אתרי חובה ופינות מקומיות.",
        "אילו חוויות אוכל ושכונות הכי שווה לגלות ב{x}?",
        "תן לי טיפים פרקטיים של מביני עניין לביקור ראשון ב{x}.",
    ]
    prompts += _expand_templates(HE_TRAVEL_PLACES, he_travel_tmpls, "he", "travel", rng, per_item=3)
    prompts += [PromptItem(p, "he", "travel") for p in HE_TRAVEL_STANDALONE]

    he_hist_tmpls = [
        "ספר את הסיפור של {x} ולמה הוא עדיין משפיע עלינו היום.",
        "מה זווית מפתיעה על {x} שספרי הלימוד לרוב מדלגים עליה?",
        "סכם בצורה זכירה את ההשפעה ההיסטורית של {x}.",
    ]
    prompts += _expand_templates(HE_HISTORY_TOPICS, he_hist_tmpls, "he", "history", rng, per_item=3)
    prompts += [PromptItem(p, "he", "history") for p in HE_HISTORY_STANDALONE]

    he_prod_tmpls = [
        "תן לי שיטה מעשית ובלי קלישאות עבור {x}.",
        "מה באמת עובד בשטח בנושא {x} כשהשבוע עמוס?",
        "שתף שלושה טיפים בעלי השפעה גבוהה עבור {x}.",
        "למה רוב האנשים נתקעים עם {x}, ומה באמת פותר את זה?",
    ]
    prompts += _expand_templates(HE_PRODUCTIVITY_TOPICS, he_prod_tmpls, "he", "productivity", rng, per_item=4)

    he_everyday_tmpls = [
        "מה עצה פרקטית ומבוססת עבור {x}?",
        "תן לי שלושה צעדים ישימים עבור {x}.",
        "איך אפשר להשתפר משמעותית בנושא {x} כבר החודש?",
        "מה הגישה הכי פשוטה ואפקטיבית עבור {x}?",
    ]
    prompts += _expand_templates(HE_EVERYDAY_TOPICS, he_everyday_tmpls, "he", "everyday", rng, per_item=4)

    prompts += [PromptItem(p, "he", "trivia") for p in HE_TRIVIA_PROMPTS]
    prompts += [PromptItem(p, "he", "casual") for p in HE_CASUAL_PROMPTS]
    prompts += [PromptItem(p, "he", "creative") for p in HE_CREATIVE_PROMPTS]

    he_comparisons = [
        ("SQL", "NoSQL", "coding"),
        ("קונטיינרים של Docker", "מכונות וירטואליות", "coding"),
        ("TCP", "UDP", "coding"),
        ("Python", "Go", "coding"),
        ("RAG", "Fine-Tuning", "ml_ai"),
        ("LoRA", "אימון מלא של כל המשקלים", "ml_ai"),
        ("למידה מונחית", "למידת חיזוק", "ml_ai"),
        ("רגולריזציית L1", "רגולריזציית L2", "ml_ai"),
        ("אטומים", "מולקולות", "science"),
        ("מזג אוויר", "אקלים", "science"),
        ("מיטוזה", "מיוזה", "science"),
        ("זרם חילופין (AC)", "זרם ישר (DC)", "science"),
        ("ממוצע", "חציון", "math"),
        ("שונות", "סטיית תקן", "math"),
        ("דיוק", "נכונות", "math"),
        ("שמן זית", "חמאה בבישול", "cooking"),
        ("אספרסו", "קולד ברו", "cooking"),
        ("הקפצה מהירה", "בישול ארוך", "cooking"),
        ("סטואיות", "אפיקוראיות", "history"),
        ("טקטיקה", "אסטרטגיה", "productivity"),
        ("יעילות", "אפקטיביות", "productivity"),
        ("שחיקה", "עייפות רגילה", "everyday"),
        ("מנטורינג", "אימון אישי", "everyday"),
        ("זיכרון קצר טווח", "זיכרון עבודה", "science"),
        ("סימפוניה קלאסית", "אלתור ג'אז", "creative"),
    ]
    for a, b, cat in he_comparisons:
        prompts.append(PromptItem(f"השווה בצורה ברורה בין {a} לבין {b}, והסבר מתי כל אחד עדיף.", "he", cat))
        prompts.append(PromptItem(f"הסבר את ההבדל בין {a} לבין {b} כאילו אני מתחיל סקרן.", "he", cat))

    # Deduplicate and exclude any exact match to EVAL_PROMPTS
    eval_set = {p.prompt.strip().lower() for p in EVAL_PROMPTS}
    seen: set[str] = set()
    unique: list[PromptItem] = []
    for item in prompts:
        key = item.prompt.strip().lower()
        if key in seen or key in eval_set:
            continue
        seen.add(key)
        unique.append(item)

    rng.shuffle(unique)
    return unique


if __name__ == "__main__":
    bank = build_prompt_bank()
    en = [p for p in bank if p.lang == "en"]
    he = [p for p in bank if p.lang == "he"]
    print(f"Total unique prompts: {len(bank)} (EN={len(en)}, HE={len(he)})")
    cats: dict[str, int] = {}
    for p in bank:
        cats[p.category] = cats.get(p.category, 0) + 1
    for k, v in sorted(cats.items()):
        print(f"  {k:15s}: {v}")
