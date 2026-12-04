from functools import lru_cache
import os
import torch


def evidence(results, limit=5):
    return [item for item in results if str(item.get('caption', '')).strip()][:limit]


def prompt_for(query, results):
    lines = [f"[{i}] {item['caption']} (source: {item.get('source', 'unknown')}; organ: {item.get('organ', 'unknown')})" for i, item in enumerate(results, 1)]
    context = "\n".join(lines)
    return (
        "You are writing an educational pathology image description using retrieved reference captions. "
        "Only describe findings supported by the references. Do not diagnose the uploaded image, "
        "infer unobserved morphology, or invent references. When evidence is insufficient, say so. "
        "Use bracketed citation numbers from the evidence.\n\n"
        f"Query: {query or 'Uploaded pathology image'}\n\nEvidence:\n{context}\n\n"
        "Write a concise description and mention uncertainty."
    )


@lru_cache(maxsize=1)
def generator():
    model_name = os.getenv('PATHO_GENERATION_MODEL', '').strip()
    if not model_name:
        return None
    from transformers import pipeline
    device = 0 if torch.cuda.is_available() else -1
    return pipeline('text-generation', model=model_name, device=device)


def describe(query, results, enabled=True):
    refs = evidence(results)
    citations = [{'id': item['id'], 'source': item.get('source', ''), 'caption': item['caption']} for item in refs]
    if not refs:
        return {'description': 'Insufficient retrieved evidence to describe the image.', 'method': 'abstain', 'references': []}
    if not enabled:
        return {'description': '', 'method': 'disabled', 'references': citations}
    model = generator()
    if model is None:
        sentences = [f"[{i}] {item['caption']}" for i, item in enumerate(refs[:3], 1)]
        return {'description': 'Related reference descriptions: ' + ' '.join(sentences) + ' These are retrieved examples, not verified findings in the query image.', 'method': 'extractive', 'references': citations}
    prompt = prompt_for(query, refs)
    output = model(prompt, max_new_tokens=int(os.getenv('PATHO_MAX_NEW_TOKENS', '180')), do_sample=False, return_full_text=False)
    return {'description': output[0]['generated_text'].strip(), 'method': 'llm', 'references': citations}
