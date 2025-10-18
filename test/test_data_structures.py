"""
Unit tests for immutable data structures.
"""

import pytest
from prompt_moo.data_structures import (
    Batch,
    DatasetSample,
    NumericFeedback,
    PredictionResult,
    Task,
    TextGradient,
    TextualFeedback,
)


class TestTask:
    """Test Task data structure."""
    
    def test_task_creation(self):
        """Test creating a task."""
        task = Task(
            task_name="fluency",
            task_description="Grammar and readability",
            task_instruction="Check grammar and clarity"
        )
        
        assert task.task_name == "fluency"
        assert task.task_description == "Grammar and readability"
        assert task.task_instruction == "Check grammar and clarity"
    
    def test_task_immutability(self):
        """Test that Task is immutable."""
        task = Task(
            task_name="fluency",
            task_description="Test",
            task_instruction="Test instruction"
        )
        
        # Typed objects from Morphic are immutable
        with pytest.raises(Exception):
            task.task_name = "new_name"
    
    def test_task_to_dict(self):
        """Test Task serialization."""
        task = Task(
            task_name="fluency",
            task_description="Test",
            task_instruction="Test instruction"
        )
        
        task_dict = task.to_dict()
        assert task_dict["task_name"] == "fluency"
        assert task_dict["task_description"] == "Test"
        assert task_dict["task_instruction"] == "Test instruction"


class TestDatasetSample:
    """Test DatasetSample data structure."""
    
    def test_sample_creation(self):
        """Test creating a dataset sample."""
        sample = DatasetSample(
            sample_id="sample1",
            inputs={"text": "Hello world", "summary": "Hi"},
            ground_truths={"fluency": 5, "coherence": 4}
        )
        
        assert sample.sample_id == "sample1"
        assert sample.inputs["text"] == "Hello world"
        assert sample.ground_truths["fluency"] == 5


class TestBatch:
    """Test Batch data structure."""
    
    def test_batch_creation(self):
        """Test creating a batch."""
        samples = [
            DatasetSample(
                sample_id=f"sample{i}",
                inputs={"text": f"text{i}"},
                ground_truths={"score": i}
            )
            for i in range(10)
        ]
        
        batch = Batch(step=0, samples=samples)
        
        assert batch.step == 0
        assert len(batch.samples) == 10


class TestPredictionResult:
    """Test PredictionResult data structure."""
    
    def test_prediction_creation(self):
        """Test creating a prediction result."""
        pred = PredictionResult(
            sample_id="sample1",
            task_outputs={"fluency": 5, "coherence": 4},
            raw_response='{"scores": {"fluency": 5, "coherence": 4}}'
        )
        
        assert pred.sample_id == "sample1"
        assert pred.task_outputs["fluency"] == 5
        assert "scores" in pred.raw_response


class TestNumericFeedback:
    """Test NumericFeedback data structure."""
    
    def test_numeric_feedback_creation(self):
        """Test creating numeric feedback."""
        feedback = NumericFeedback(
            task_name="fluency",
            metric_name="accuracy",
            value=0.85,
            optimization_direction="maximize",
            aggregated_from_samples=["sample1", "sample2"]
        )
        
        assert feedback.task_name == "fluency"
        assert feedback.metric_name == "accuracy"
        assert feedback.value == 0.85
        assert feedback.optimization_direction == "maximize"
        assert len(feedback.aggregated_from_samples) == 2


class TestTextualFeedback:
    """Test TextualFeedback data structure."""
    
    def test_textual_feedback_creation(self):
        """Test creating textual feedback."""
        feedback = TextualFeedback(
            task_name="fluency",
            feedback_text="The predictions are too high",
            aggregated_from_samples=["sample1", "sample2"]
        )
        
        assert feedback.task_name == "fluency"
        assert "too high" in feedback.feedback_text
        assert len(feedback.aggregated_from_samples) == 2


class TestTextGradient:
    """Test TextGradient data structure."""
    
    def test_text_gradient_creation(self):
        """Test creating text gradient."""
        gradient = TextGradient(
            task_name="fluency",
            gradient_text="Improve clarity by focusing on readability",
            based_on_feedbacks=["feedback1", "feedback2"]
        )
        
        assert gradient.task_name == "fluency"
        assert "clarity" in gradient.gradient_text
        assert len(gradient.based_on_feedbacks) == 2

