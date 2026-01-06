"""Test script for the attribution library.

This script demonstrates and tests all functionalities of the attribution library:
- Utility functions (aggregate_server_citations, calculate_contribution)
- LLM-based citation (construct_citation_prompt, run_llm_attribution_pipeline)
- Embedding-based citation (auto_cite_response, run_embedding_attribution_pipeline)
"""

from attribution import (
    # Core utilities
    aggregate_server_citations,
    calculate_contribution,
    # LLM-based citation
    GenerateAnswerWithCitations,
    construct_citation_prompt,
    run_llm_attribution_pipeline,
    # Embedding-based citation
    auto_cite_response,
    run_embedding_attribution_pipeline,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_N_GRAM_SIZE,
)


def test_utility_functions():
    """Test aggregate_server_citations and calculate_contribution."""
    print("=" * 60)
    print("Testing Utility Functions")
    print("=" * 60)

    # Sample response with citations
    llm_response = """
    <cite:1>The capital of France is Paris.</cite>
    <cite:2>Python was created by Guido van Rossum.</cite>
    <cite:[1,3]>Paris is known for the Eiffel Tower and great cuisine.</cite>
    """

    # Node to server mapping
    node_to_server_map = {
        1: "geography_server",
        2: "programming_server",
        3: "geography_server",
    }

    # Test aggregate_server_citations
    print("\n1. Testing aggregate_server_citations:")
    stats = aggregate_server_citations(llm_response, node_to_server_map)
    print(f"   Citation stats: {stats}")

    # Test calculate_contribution
    print("\n2. Testing calculate_contribution:")
    profit_share = calculate_contribution(stats, k_multi=1.5, k_single=1.0)
    print(f"   Profit share: {profit_share}")

    return stats, profit_share


def test_llm_based_citation():
    """Test LLM-based citation functions."""
    print("\n" + "=" * 60)
    print("Testing LLM-Based Citation")
    print("=" * 60)

    # Sample context
    context = {
        1: "Paris is the capital of France. It is known for the Eiffel Tower.",
        2: "Python is a programming language created by Guido van Rossum in 1991.",
        3: "French cuisine is world-renowned, especially in Paris.",
    }

    query = "Tell me about Paris and Python programming."

    # Test construct_citation_prompt
    print("\n1. Testing construct_citation_prompt:")
    prompt = construct_citation_prompt(query, context)
    print(f"   Generated prompt (first 200 chars): {prompt[:200]}...")

    # Test run_llm_attribution_pipeline with a pre-generated response
    print("\n2. Testing run_llm_attribution_pipeline:")
    generated_response = """
    <cite:[1]>Paris is the capital of France and is known for the Eiffel Tower.</cite>
    <cite:[2]>Python is a programming language created by Guido van Rossum in 1991.</cite>
    <cite:[1,3]>Paris is also famous for its world-renowned French cuisine.</cite>
    """

    node_map = {
        1: "travel_server",
        2: "tech_server",
        3: "food_server",
    }

    result = run_llm_attribution_pipeline(
        generated_response=generated_response,
        node_map=node_map,
        k_multi=1.5,
        k_single=1.0
    )
    print(f"   Stats: {result['stats']}")
    print(f"   Profit share: {result['profit_share']}")

    return result


def test_embedding_based_citation():
    """Test embedding-based citation functions."""
    print("\n" + "=" * 60)
    print("Testing Embedding-Based Citation")
    print("=" * 60)

    print(f"\n   Default embedding model: {DEFAULT_EMBEDDING_MODEL}")
    print(f"   Default similarity threshold: {DEFAULT_SIMILARITY_THRESHOLD}")
    print(f"   Default n-gram size: {DEFAULT_N_GRAM_SIZE}")

    # Sample response (without citations)
    response = "Paris is the capital of France. The Eiffel Tower is located there. Python was created by Guido."

    # Context sources
    context = {
        1: "Paris is the capital city of France, located in Western Europe.",
        2: "The Eiffel Tower is a famous landmark in Paris, built in 1889.",
        3: "Python is a programming language created by Guido van Rossum.",
    }

    # Server mapping
    server_map = {
        1: "geography_server",
        2: "landmarks_server",
        3: "programming_server",
    }

    # Test auto_cite_response
    print("\n1. Testing auto_cite_response:")
    print("   (This may take a moment to load the embedding model...)")
    cited_response = auto_cite_response(
        response=response,
        context=context,
        server_map=server_map,
        similarity_threshold=0.5,  # Lower threshold for demo
        n_gram_size=3,
    )
    print(f"   Original response: {response}")
    print(f"   Cited response: {cited_response}")

    # Test run_embedding_attribution_pipeline
    print("\n2. Testing run_embedding_attribution_pipeline:")
    result = run_embedding_attribution_pipeline(
        response_text=response,
        context=context,
        node_map=server_map,
        k_multi=1.5,
        k_single=1.0,
        similarity_threshold=0.5,
        n_gram_size=3,
    )
    print(f"   Cited response: {result['cited_response']}")
    print(f"   Stats: {result['stats']}")
    print(f"   Profit share: {result['profit_share']}")

    return result


def test_dspy_signature():
    """Test the DSPy signature class."""
    print("\n" + "=" * 60)
    print("Testing DSPy Signature")
    print("=" * 60)

    print("\n1. GenerateAnswerWithCitations signature:")
    print(f"   Docstring: {GenerateAnswerWithCitations.__doc__[:100]}...")
    print(f"   Input fields: sources, query")
    print(f"   Output fields: answer")


def main():
    """Run all tests."""
    print("\n" + "#" * 60)
    print("# Attribution Library Test Suite")
    print("#" * 60)

    # Test 1: Utility functions
    test_utility_functions()

    # Test 2: LLM-based citation
    test_llm_based_citation()

    # Test 3: DSPy signature
    test_dspy_signature()

    # Test 4: Embedding-based citation (runs last as it loads models)
    test_embedding_based_citation()

    print("\n" + "=" * 60)
    print("All tests completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
