from unittest.mock import patch

from core.agents.research_rag_agent import PaperAnswer, ask_about_paper


PAPER = {
    'id': 1, 'title': 'Test paper',
    'source_chunks': [{'id': 17, 'page': 1, 'text':
        'The model accepts 3 x 224 x 224 images and predicts 1000 classes.'}],
}


def test_tutor_receives_actual_pdf_and_preserves_supported_answer():
    answer = PaperAnswer(answer='The input is 3 x 224 x 224, with 1000 classes (page 1).', cited_chunk_ids=[17])
    with patch('core.agents.research_rag_agent._client.chat.completions.create', return_value=answer) as call:
        result = ask_about_paper(PAPER, [], 'What input size and classes?')
    assert result['answer'] == answer.answer
    messages = call.call_args.kwargs['messages']
    assert '3 x 224 x 224' in messages[1]['content']
    assert '[chunk 17, page 1]' in messages[1]['content']
    assert 'Never invent quotations' in messages[0]['content']


def test_tutor_rejects_fabricated_quote_even_with_valid_source_id():
    answer = PaperAnswer(answer='The paper says “We train on 32x32 images with ten classes.”', cited_chunk_ids=[17])
    with patch('core.agents.research_rag_agent._client.chat.completions.create', return_value=answer):
        result = ask_about_paper(PAPER, [], 'What input size?')
    assert 'could not verify the quoted text' in result['answer']


def test_tutor_rejects_unknown_citation():
    answer = PaperAnswer(answer='Ten classes.', cited_chunk_ids=[99])
    with patch('core.agents.research_rag_agent._client.chat.completions.create', return_value=answer):
        result = ask_about_paper(PAPER, [], 'What classes?')
    assert 'could not verify an answer' in result['answer']


def test_tutor_does_not_invent_details_without_pdf_text():
    with patch('core.agents.research_rag_agent._client.chat.completions.create') as call:
        result = ask_about_paper({'id': 1, 'title': 'ResNet'}, [], 'What classes?')
    assert 'no extracted PDF source text' in result['answer']
    call.assert_not_called()
