from agents import  (
    planner_chain,
    build_search_agent,
    build_reader_agent,
    writer_chain,
    reviewer_chain,
    ask_agent
)

def show_step(title: str):
    print("\n" + "=" * 50)
    print(title)
    print("="*50)

def run_research_pipeline(topic: str) -> dict:
    state = {}

    # step 1
    show_step("step 1: Planner is breaking the topic into questions.....")
    plan = planner_chain.invoke({ "topic": topic })
    questions = [line.strip()  for line in plan.split("\n") if line.strip()]
    state["questions"] = questions

    for q in questions:
        print("->", q)

    # step 2
    show_step("step 2: Search agent is researching every question....")
    search_agent = build_search_agent()
    all_result = []
    for q in questions:
        print("\n searching:", q)
        answer = ask_agent(search_agent, f"Find recent, reliable and detailed information about: {q}")
        all_result.append(f"QUESTION: {q}\n{answer}")

    state["search_result"] = "\n\n".join(all_result)
    print("\n search result ", state["search_result"])

    # step 3
    show_step("step 3: Reader agent is scraping top resources ....")
    reader_agent = build_reader_agent()
    state["scraped_content"] = ask_agent(
        reader_agent,
        f"Based on the following search result about '{topic}'"
        f"Pick the most relevant URL and scrape it for deeper content. \n\n"
        f"Search Result: \n {state["search_result"][:2000]}"
    )

    print("\n scraped content: \n", state["scraped_content"])

    # step 4
    show_step("step 4: Writer is drafting the report ....")
    research_combine = (
        f"SEARCH RESULTS : \n {state["search_result"]} \n\n"
        f"DETAILED SCRAPPED CONTENT: \n {state["scraped_content"]} " 
    )
    state["report"] = writer_chain.invoke({
        "topic": topic,
        "research": research_combine
    })

    print("\n Final Report\n", state["report"])

    # step 5
    show_step("step 5: Reviewer is reviewing the report ....")
    state["feedback"] = reviewer_chain.invoke({
        "report": state["report"]
    })

    print("\n reviewer feedback \n", state["feedback"])
    
    return state

if __name__ == "__main__":
    topic = input("/n Enter a research topic: ")
    run_research_pipeline(topic)