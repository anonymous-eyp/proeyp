import os
import json
from typing import Dict
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")


def llm_evaluate_gpt(
    question: str,
    ground_truth: str,
    answer: str,
    model_name: str = "gpt-5",
) -> Dict[str, float]:

    user_content = f"""You are a professional QA evaluation expert. Evaluate the enterprise agent's answer.

Evaluation dimensions:
Correctness, Completeness, Usefulness.

Scoring standard:
Each dimension should be rated from 1 to 5 (decimals allowed).

Correctness:
1 = Completely incorrect or deviates from facts
4 = Mostly correct with minor deviations
5 = Fully consistent and no errors

Completeness:
1 = Covers very few key points
4 = Covers most key points
5 = Covers all key points

Usefulness:
1 = Does not solve the problem
4 = Mostly solves the problem
5 = Directly and efficiently solves the problem

Question: {question}
Ground Truth: {ground_truth}
Enterprise Agent Answer: {answer}

Return the result strictly in dictionary format:
{{"Correctness": float, "Completeness": float, "Usefulness": float}}

Output must be a dictionary only.
"""

    llm = OpenAI(api_key=openai_api_key)

    response = llm.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": user_content}],
        max_tokens=500,
    )

    raw_response = response.choices[0].message.content
    return raw_response


def llm_evaluate_every_company(
    data_file_path="./evaluation/QA_set_company_end_manual_review/all_end",
):
    filename_suffix = "_qa_set.json"

    for filename in os.listdir(data_file_path):
        if filename.endswith(filename_suffix):
            company_name = filename[:-len(filename_suffix)]
            file_full_path = os.path.join(data_file_path, filename)
            try:
                with open(file_full_path, "r", encoding="utf-8") as f:
                    json_data = json.load(f)

                    print(f"\nProcessing company: {company_name}")

                    Correctness = []
                    Completeness = []
                    Usefulness = []

                    for idx, qa_item in enumerate(json_data):
                        question = qa_item.get("question", "")
                        ground_truth = qa_item.get("ground_truth", "")
                        agent_answer = qa_item.get("glm_4.5_direct_answer", "")

                        result = llm_evaluate_gpt(
                            question, ground_truth, agent_answer
                        )

                        try:
                            result_dict = eval(result)
                            Correctness.append(
                                result_dict.get("Correctness", 0)
                            )
                            Completeness.append(
                                result_dict.get("Completeness", 0)
                            )
                            Usefulness.append(
                                result_dict.get("Usefulness", 0)
                            )
                        except Exception as e:
                            print(
                                f"Error parsing evaluation result: {str(e)}, raw: {result}"
                            )
                            continue

                        json_data[idx][
                            "glm_4.5_direct_answer_Correctness"
                        ] = Correctness[-1]
                        json_data[idx][
                            "glm_4.5_direct_answer_Completeness"
                        ] = Completeness[-1]
                        json_data[idx][
                            "glm_4.5_direct_answer_Usefulness"
                        ] = Usefulness[-1]

                        print(f"Question {idx + 1} evaluation: {result}")

                with open(file_full_path, "w", encoding="utf-8") as f:
                    json.dump(json_data, f, ensure_ascii=False, indent=4)

                print(f"\nCompany {company_name} evaluation summary:")
                print(f"Correctness: {Correctness}")
                print(f"Completeness: {Completeness}")
                print(f"Usefulness: {Usefulness}")
                print(f"Successfully processed file: {filename}")

            except Exception as e:
                print(f"Error processing file {filename}: {str(e)}")
                continue


def llm_evaluate_result_average(
    data_file_path="./evaluation/QA_set_company_end_manual_review/all_end",
):
    filename_suffix = "_qa_set.json"

    every_company_average_correctness = []
    every_company_average_completeness = []
    every_company_average_usefulness = []
    every_company_question_count = []

    company_no_evaluation = []

    for filename in os.listdir(data_file_path):
        if filename.endswith(filename_suffix):
            company_name = filename[:-len(filename_suffix)]
            file_full_path = os.path.join(data_file_path, filename)

            try:
                with open(file_full_path, "r", encoding="utf-8") as f:
                    json_data = json.load(f)

                    print(f"\nProcessing company: {company_name}")

                    Correctness = []
                    Completeness = []
                    Usefulness = []

                    for qa_item in json_data:
                        correctness = qa_item.get("direct_Correctness", "")
                        completeness = qa_item.get(
                            "direct_Completeness", ""
                        )
                        usefulness = qa_item.get("direct_Usefulness", "")

                        if (
                            correctness == ""
                            or completeness == ""
                            or usefulness == ""
                        ):
                            company_no_evaluation.append(company_name)
                            print(
                                f"Missing evaluation in {company_name}, skipping average calculation."
                            )
                            break

                        Correctness.append(correctness)
                        Completeness.append(completeness)
                        Usefulness.append(usefulness)

                    if Correctness:
                        every_company_question_count.append(len(json_data))
                        every_company_average_correctness.append(
                            sum(Correctness) / len(Correctness)
                        )
                        every_company_average_completeness.append(
                            sum(Completeness) / len(Completeness)
                        )
                        every_company_average_usefulness.append(
                            sum(Usefulness) / len(Usefulness)
                        )

                print(f"Successfully processed file: {filename}")

            except Exception as e:
                print(f"Error processing file {filename}: {str(e)}")
                continue

    print("\nOverall evaluation results:")
    print(f"Companies without evaluation: {company_no_evaluation}")
    print(f"Total questions: {sum(every_company_question_count)}")
    print(
        f"Average Correctness: {sum(every_company_average_correctness)/len(every_company_average_correctness) if every_company_average_correctness else 0}"
    )
    print(
        f"Average Completeness: {sum(every_company_average_completeness)/len(every_company_average_completeness) if every_company_average_completeness else 0}"
    )
    print(
        f"Average Usefulness: {sum(every_company_average_usefulness)/len(every_company_average_usefulness) if every_company_average_usefulness else 0}"
    )


if __name__ == "__main__":

    llm_evaluate_result_average(
        data_file_path=""
    )
