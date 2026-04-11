from pydantic import BaseModel, Field


class LayerConfig(BaseModel):
    """A single hidden layer in a network head.

    Fields:
        units      : Number of neurons (output features of the linear layer).
        layer_norm : Apply LayerNorm after the linear layer, before ReLU.
        residual   : Add a skip connection from the layer input to its output.
                     When input and output dims differ a bias-free linear
                     projection is inserted on the skip path automatically.
    """

    units: int = 64
    layer_norm: bool = True
    residual: bool = True


class HeadConfig(BaseModel):
    """Configuration for one MLP head.

    ``layers`` specifies only the *hidden* layers; the output layer is always
    added automatically with the dimension fixed by the game (5 for trump,
    36 for card, 1 for critic).
    """

    layers: list[LayerConfig] = Field(default_factory=lambda: [LayerConfig(units=64)])


class QNetworkConfig(BaseModel):
    """Architecture for the two-headed Jass Q-network."""

    trump: HeadConfig = Field(
        default_factory=lambda: HeadConfig(layers=[LayerConfig(units=64)])
    )
    card: HeadConfig = Field(
        default_factory=lambda: HeadConfig(
            layers=[
                LayerConfig(units=512),
                LayerConfig(units=256),
            ]
        )
    )


class ActorCriticNetworkConfig(BaseModel):
    """Architecture for the PPO actor-critic network.

    actor_trump : trump head of the actor   (37  → 5,  shared for 0a/0b)
    actor_card  : card head of the actor    (1681 → 36)
    critic      : shared HeadConfig for both critic heads (input dim
                  is determined at construction time by centralized obs size).
    """

    actor_trump: HeadConfig = Field(
        default_factory=lambda: HeadConfig(layers=[LayerConfig(units=64)])
    )
    actor_card: HeadConfig = Field(
        default_factory=lambda: HeadConfig(
            layers=[
                LayerConfig(units=512),
                LayerConfig(units=256),
            ]
        )
    )
    critic: HeadConfig = Field(
        default_factory=lambda: HeadConfig(
            layers=[
                LayerConfig(units=512),
                LayerConfig(units=256),
            ]
        )
    )
