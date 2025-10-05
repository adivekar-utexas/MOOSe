from abc import ABC, abstractmethod
from morphic import Registry

from lib.utils.llm_utils import PromptPrediction
from lib.utils.loss_fn_utils import LossFunction
from lib.utils.prompt_template_utils import PromptTemplate

## Use typed class
class TextualFeedback(ABC, Registry): ## Example Level
  def __init__(self, prompt_template: PromptTemplate, loss_fn: LossFunction, prediction: PromptPrediction):
    self.prompt_template = prompt_template
    self.scores = loss_fn.evals
    self.reflection = loss_fn.reflection
    self.prediction = prediction


## Textual Gradient computer should contain a list of PromptPredictions as a parameter

