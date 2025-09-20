"""
Unit tests for ChannelCompressorLite module.
"""

import torch
import pytest
from src.models.channel_compressor import ChannelCompressorLite, create_channel_compressor


class TestChannelCompressorLite:
    """Test cases for ChannelCompressorLite."""
    
    def test_initialization(self):
        """Test module initialization with default parameters."""
        compressor = ChannelCompressorLite(
            in_C=64, 
            in_d=64, 
            target_shape=(128, 8, 8), 
            latent_dim=256
        )
        
        assert compressor.in_C == 64
        assert compressor.in_d == 64
        assert compressor.target_shape == (128, 8, 8)
        assert compressor.latent_dim == 256
        
        # Check that modules are properly initialized
        assert hasattr(compressor, 'linear_down')
        assert hasattr(compressor, 'linear_up')
        assert hasattr(compressor, 'activation')
        assert hasattr(compressor, 'dropout')
        assert hasattr(compressor, 'fallback_linear')
    
    def test_forward_basic(self):
        """Test basic forward pass."""
        B, C, d = 2, 64, 64
        x = torch.randn(B, C, d)
        
        compressor = ChannelCompressorLite(
            in_C=C, 
            in_d=d, 
            target_shape=(128, 8, 8), 
            latent_dim=256
        )
        
        bottleneck_feat, aux_loss = compressor(x)
        
        # Check output shapes
        assert bottleneck_feat.shape == (B, 128, 8, 8)
        assert aux_loss is None
        
        # Check output type
        assert isinstance(bottleneck_feat, torch.Tensor)
        assert bottleneck_feat.dtype == x.dtype
    
    def test_forward_different_dtypes(self):
        """Test forward pass with different data types."""
        B, C, d = 1, 32, 32
        target_shape = (64, 4, 4)
        
        compressor = ChannelCompressorLite(
            in_C=C, 
            in_d=d, 
            target_shape=target_shape, 
            latent_dim=128
        )
        
        # Test float32
        x_f32 = torch.randn(B, C, d, dtype=torch.float32)
        bottleneck_feat_f32, _ = compressor(x_f32)
        assert bottleneck_feat_f32.dtype == torch.float32
        
        # Test float16 (if available)
        if torch.cuda.is_available():
            x_f16 = torch.randn(B, C, d, dtype=torch.float16)
            bottleneck_feat_f16, _ = compressor(x_f16)
            assert bottleneck_feat_f16.dtype == torch.float16
    
    def test_forward_different_shapes(self):
        """Test forward pass with different input shapes."""
        compressor = ChannelCompressorLite(
            in_C=32, 
            in_d=64, 
            target_shape=(96, 6, 6), 
            latent_dim=128
        )
        
        # Test different batch sizes
        for B in [1, 2, 4]:
            x = torch.randn(B, 32, 64)
            bottleneck_feat, aux_loss = compressor(x)
            assert bottleneck_feat.shape == (B, 96, 6, 6)
            assert aux_loss is None
    
    def test_factory_function(self):
        """Test factory function create_channel_compressor."""
        compressor = create_channel_compressor(
            in_C=64, 
            in_d=64, 
            target_shape=(128, 8, 8), 
            latent_dim=256
        )
        
        assert isinstance(compressor, ChannelCompressorLite)
        assert compressor.in_C == 64
        assert compressor.in_d == 64
        assert compressor.target_shape == (128, 8, 8)
        assert compressor.latent_dim == 256
    
    def test_gradient_flow(self):
        """Test that gradients flow properly through the module."""
        B, C, d = 2, 32, 32
        x = torch.randn(B, C, d, requires_grad=True)
        
        compressor = ChannelCompressorLite(
            in_C=C, 
            in_d=d, 
            target_shape=(64, 4, 4), 
            latent_dim=128
        )
        
        bottleneck_feat, aux_loss = compressor(x)
        loss = bottleneck_feat.sum()
        loss.backward()
        
        # Check that gradients exist
        assert x.grad is not None
        assert x.grad.shape == x.shape
        
        # Check that module parameters have gradients
        for param in compressor.parameters():
            if param.requires_grad:
                assert param.grad is not None
    
    def test_training_eval_modes(self):
        """Test behavior in training vs eval modes."""
        B, C, d = 1, 16, 16
        x = torch.randn(B, C, d)
        
        compressor = ChannelCompressorLite(
            in_C=C, 
            in_d=d, 
            target_shape=(32, 2, 2), 
            latent_dim=64
        )
        
        # Test training mode
        compressor.train()
        bottleneck_feat_train, _ = compressor(x)
        
        # Test eval mode
        compressor.eval()
        with torch.no_grad():
            bottleneck_feat_eval, _ = compressor(x)
        
        # In eval mode, dropout should be disabled
        # The outputs might be slightly different due to dropout
        assert bottleneck_feat_train.shape == bottleneck_feat_eval.shape
    
    def test_edge_cases(self):
        """Test edge cases and error handling."""
        # Test with minimum dimensions
        compressor = ChannelCompressorLite(
            in_C=1, 
            in_d=1, 
            target_shape=(1, 1, 1), 
            latent_dim=2
        )
        
        x = torch.randn(1, 1, 1)
        bottleneck_feat, aux_loss = compressor(x)
        assert bottleneck_feat.shape == (1, 1, 1, 1)
        assert aux_loss is None
        
        # Test with wrong input dimensions (should raise assertion in debug mode)
        x_wrong = torch.randn(1, 2, 1)  # Wrong C dimension
        # This should work in non-debug mode or when training=False
        compressor.eval()
        bottleneck_feat, aux_loss = compressor(x_wrong)
        assert aux_loss is None


def test_integration_with_main_model():
    """Test integration with CherryFusionNet."""
    from src.models import CherryFusionNet
    
    B, C = 1, 64
    time_x = torch.randn(B, C, 250)
    chan_x = torch.randn(B, C, 500)
    freq_x = torch.randn(B, C, 32, 16)
    
    # Test with channel compressor enabled
    model = CherryFusionNet(
        c_channels=C, 
        hidden_dim=64, 
        fmri_channels=30,
        use_channel_compressor=True,
        compressor_target_shape=(128, 8, 8)
    )
    
    model.eval()
    with torch.no_grad():
        output = model(time_x, chan_x, freq_x)
    
    # Check output shape
    assert output.shape == (B, 30, 64, 64)
    assert output.dtype == time_x.dtype


if __name__ == "__main__":
    # Run basic tests
    test_compressor = TestChannelCompressorLite()
    
    print("Running ChannelCompressorLite tests...")
    test_compressor.test_initialization()
    print("✓ Initialization test passed")
    
    test_compressor.test_forward_basic()
    print("✓ Basic forward test passed")
    
    test_compressor.test_forward_different_dtypes()
    print("✓ Different dtypes test passed")
    
    test_compressor.test_factory_function()
    print("✓ Factory function test passed")
    
    test_compressor.test_gradient_flow()
    print("✓ Gradient flow test passed")
    
    test_compressor.test_edge_cases()
    print("✓ Edge cases test passed")
    
    test_integration_with_main_model()
    print("✓ Integration test passed")
    
    print("All tests passed! ✓")
