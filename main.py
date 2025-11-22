from pydantic import BaseModel, Field
import os
import json
from typing import List, Dict

from llama_index.llms.openai import OpenAI


class Headers(BaseModel):
  subject: str = Field(description="The subject of the email")
  from_add: str = Field(description="The email address of the sender")
  to_add: str = Field(description="The email address of the recipient")
  recieved_date: str = Field(description="The date on which the email was recieved")


class Materials(BaseModel):
  materials: List[str] = Field(description="The list of materials for each component")

class Component(BaseModel):
  name: str = Field(description="The name of the component in Bill of Materials")
  materials: List[Materials]


class BillOfMaterials(BaseModel):
  components: List[Component]

class Email(BaseModel):
  header : Headers
  BillOfMaterials: BillOfMaterials
  summary: str = Field(description="A brief summary of the entire email")




class Extractor:
  def __init__(self) -> None:
    api_key = os.getenv("OPENAI_API_KEY")
    llm = OpenAI(model="o4-mini", api_key=api_key)
    sllm = llm.as_structured_llm(Email)
    self.llm=sllm

  def read_dataset(self, dir_path):
    files = os.listdir(dir_path)
    for file in files:
      file_path = os.path.join(dir_path, file)

      with open(file_path) as txt_file:
        yield (txt_file.read(), file)

  def extract(self, in_dir_path, out_dir_path):
    for data, file_name in self.read_dataset(in_dir_path):
      response = self.llm.complete(data)
      json_response = json.loads(response.text)

      file_path = os.path.join(out_dir_path, file_name.replace("txt", "json"))
      with open(file_path, "w") as json_file:
        json.dump(json_response, json_file, indent=2)



if __name__ == "__main__":
  ext = Extractor()
  ext.extract('dataset', 'result')


