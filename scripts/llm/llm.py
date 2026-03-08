import os
import json
import time
from cerebras.cloud.sdk import Cerebras
from schema import TextMultiLabelClassificationBatchExample
from prompt import create_prompt,random_picker
from few_shot_examples import few_shot_examples
from dotenv import load_dotenv

load_dotenv()
client = Cerebras(api_key=os.environ.get("CEREBRAS_API_KEY"))


def stats(examples):
    unique_labels = set(label for e in examples for label in e.labels)
    avg_text_len = sum(len(e.text.split()) for e in examples) / len(examples)
    avg_labels = sum(len(e.labels) for e in examples) / len(examples)
    sample = examples[-1]  # show latest example
    print(f"Total examples : {len(examples)}")
    print(f"Unique labels  : {len(unique_labels)}")
    print(f"Avg text length: {avg_text_len:.1f} words")
    print(f"Avg labels/text: {avg_labels:.1f}")
    print(f"Sample         : {sample.text} → {sample.labels}")



def generate(num_samples=1000, batch_size=10):
    all_examples = []
    num_batches = num_samples // batch_size
    

    for i in range(num_batches):
        while True:
            try:
                user_prompt = create_prompt(few_shot_examples, num_examples=batch_size)
                completion = client.chat.completions.create(
                    model="gpt-oss-120b",
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant that generates diverse text multi label classification training data."},
                        {"role": "user", "content": user_prompt}
                    ],
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": "TextClassificationBatch",
                            "strict": True,
                            "schema": TextMultiLabelClassificationBatchExample.model_json_schema()
                        }
                    }
                )
                break
            except Exception as e:
                print(f"Error during API call: {e}. Retrying in 60 seconds...")
                time.sleep(60)
        
        batch = TextMultiLabelClassificationBatchExample.model_validate_json(
            completion.choices[0].message.content
        )
        all_examples.extend(batch.examples)
        print(f"Batch {i+1}/{num_batches} — {len(all_examples)} examples collected")

        print("--Stats--")
        stats(all_examples)
        print("\n")

        save(all_examples, "data/synthetic_data.json")
        time.sleep(2) # cerebras rateing 30 req per minute so 1 request every 2 seconds
        


    return all_examples


def save(data, filepath):
    with open(filepath, "w") as f:
        json.dump([e.model_dump() for e in data], f, indent=2)


if __name__ == "__main__":
    data = generate(num_samples=1000, batch_size=10)
    print("--Overall Stats--")
    stats(data)
    print(f"Saved {len(data)} examples to data/synthetic_data.json")
