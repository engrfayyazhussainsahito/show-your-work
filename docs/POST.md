# I built a digit recognizer that shows its work. Thick pen strokes broke it.

Draw a digit and a small network reads it. Every number it computes is on screen: your drawing cut into 14×14 squares, 24 hidden neurons, 10 outputs, with the weights of each neuron drawn as a little image. You can walk through an answer one layer at a time, make it learn from scratch, or tell it what you drew and watch its weights move.

I started with a convolutional network that scored 99.6% on MNIST. It looked great. Then I tested it the way you would actually use it, by altering the test digits before reading them.

- Make the strokes thicker and it fell from 99.8% to 84%.
- Add speckle noise and it fell to 87%.
- Rotate or slant the digits and it barely moved.

The small network I could draw completely was worse on clean digits (95.8%), and it collapsed on thick strokes too (60%), until I trained it with stroke-width, slant and rotation variation. That cost one point on clean digits and gained 24 on thick ones.

For the CNN, a 2×2 minimum filter that thins strokes when a digit holds much more ink than a typical MNIST digit raised the thick-stroke score from 84% to 91%, with no change on clean digits. It was a few lines of code and it was only visible because I measured.

What I could not measure from where I worked is how it does on real people drawing with a mouse or finger. The page has a button that copies your labelled drawings so anyone can find out.

Two things I would tell someone building a similar demo. Make the thing you show the thing that answers, and put a second, more accurate model behind it as a labelled second opinion. And publish the stress table next to the headline accuracy, because the headline number is the one that flatters you.

Code, training scripts and test notes: the repository.
