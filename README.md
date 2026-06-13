# Java ML Library

Minimal code for running MLPs in Java. Example in `src/main/java/mllib/Main.java`. Complete build script in `cli-scripts.txt`.

## Some Background

OOP has always been one of my weak points in programming, so I thought: why not try to port the `node-ml-lib` repo into Java and learn how to write idiomatic object-oriented code? Turns out that project was way too ambitious, and so I made the decision of porting only the simplest model in that repo, being plain feed-forward nets, or MLPs.

There were two primary problems I had, transitioning from mostly procedural languages like JS/Python to Java, the first being file organization and the module system, and the second is working with interfaces and static methods.

The first was the easier one, since after learning how classes and methods were scoped and how package boundaries were determined, the rules surrounding file organization became much more manageable. The second on the other hand was much more difficult, primarily because it was more of an architectural issue than a syntax one.

The `DenseLayer` class should ideally expose an interface which automatically applies an activation function (out of many) to the output, but when implementing it, I realized that classes cannot be passed in as arguments for a constructor. The static activation methods then cannot be called from within `DenseLayer`. I was stuck in this problem for quite a while, I thought: "pure functions shouldn't be instantiated and static methods are the canonical solution."

What I didn't consciously realize was that this is really an inheritance/polymorphism problem; a common type needs to be passed to the constructor, and a specialized version of the method is called from the common method. This is impossible with static methods and without an interface; and after lots of adjustments, the singleton design pattern came to mind. One instance is created to represent the pure activation functions, and that instance is the one passed in to the `DenseLayer` constructor, which accepts any class that implements the `Activation` interface. 

In hindsight, this was a simple problem. Sometimes, previous experience can interfere, and bias toward previously correct solutions lead to incorrect assumptions, and those assumptions reinforce themselves further and further, until I or someone else will debug this at 2 AM thinking why there are weird callback-workarounds everywhere.

The final result definitely has some points that can be improved, but this project has taught me a lot, both practical OOP knowledge, and how to think more flexibly in different environments.

## License

MIT
