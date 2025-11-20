import ollama

embedding_model = 'hf.co/CompendiumLabs/bge-base-en-v1.5-gguf'
language_model = 'hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF'

dataset = []
with open ('cat-facts.txt', 'r', encoding="utf-8") as file:
    dataset = file.readlines()

vector_db = []


def add_chunk_to_database(chunk):
    embedded = ollama.embed(model=embedding_model, input=chunk)['embeddings'][0]
    vector_db.append((chunk, embedded))


for i, chunk in enumerate(dataset):
    add_chunk_to_database(chunk)
    print(f'Added chunk {i+1}/{len(dataset)} to database')


def cosine_similarity(a, b):
  dot_product = sum([x * y for x, y in zip(a, b)])
  norm_a = sum([x ** 2 for x in a]) ** 0.5
  norm_b = sum([x ** 2 for x in b]) ** 0.5
  return dot_product / (norm_a * norm_b)


def retrive(query, top_n=3):
    query_emb = ollama.embed(model=embedding_model, input=query)['embeddings'][0]
    similarities = []
    for chunk, embedded in vector_db:
        similarity = cosine_similarity(query_emb, embedded)
        similarities.append((chunk, similarity))
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:top_n]


input_query = input('Ask me any question: ')
retrive_knowledge = retrive(input_query)
for chunk, similarity in retrive_knowledge:
    print(f'{chunk} has {similarity:.2f} similarity')

instruction_prompt = f'''You are a helpful chatbot.
Use only following pieces of context to answer the question. Don't make up any new information.
{''.join([f' - {chunk}' for chunk, similarity in retrive_knowledge])}
'''
print(instruction_prompt)
stream = ollama.chat(
    model=language_model,
    messages=[
        {'role': 'system', 'content': instruction_prompt},
        {'role': 'user', 'content': input_query},
    ],
    stream=True,
)

print('Chatbot Response:')
for chunk in stream:
    print(chunk['message']['content'], end='', flush=True)