import few_shot_examples
import random


topics=["Finance", "Economy", "Biology", "Environment", "Animals", "Politics", "Health", "Technology", "Sports", "Entertainment", "Education", "Travel", "Food", "Fashion", "Art", "History", "Science", "Music", "Literature", "Business"
        ]

sub_topic=["Stock Market", "Cryptocurrency", "Elections", "COVID-19", "Artificial Intelligence", "Football", "Movies", "Universities", "Restaurants", "Sustainable Fashion", "Renaissance Art", "World War II", "Quantum Physics", "Classical Music", "Contemporary Literature", "Startups"]


def random_picker(topics, sub_topic):
    topic = random.choice(topics)
    sub = random.choice(sub_topic)
    num_label=random.randint(1,5)
    return topic, sub, num_label    


def create_prompt(few_shot_examples, num_examples=10):
    
    topic, sub, num_label = random_picker(topics, sub_topic)

    examples_str = "\n".join([
        f'- Text: "{e["text"]}"\n  Labels: {e["labels"]}'
        for e in few_shot_examples
    ])

    # Building the initial part of the prompt
    prompt = f"""Generate {num_examples} diverse text classification examples about
    {topic} (sub-topic: {sub}).

    Available labels: {", ".join(topics)}

    Rules:
    - Each text should be 1-2 realistic sentences
    - Assign exactly {num_label} relevant labels from the available labels list per text
    - Be diverse, don't repeat the same topic

    Here are some examples:
    {examples_str}

    Now generate {num_examples} new examples."""

    return prompt